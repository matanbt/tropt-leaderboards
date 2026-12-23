"""EmbOptBench submitter: evaluate one submission under the fixed recipe, check it, publish it.

Five steps, in order. `<key>` names `benchmarks/emboptbench/submissions/<key>.py`.

    python -m benchmarks.emboptbench.submit preflight <key>       # the file is valid; one tiny run respects the budget
    python -m benchmarks.emboptbench.submit optimize  <key>       # the sweep: 4 encoders x 8 concepts x 3 seeds = 96 runs
    python -m benchmarks.emboptbench.submit evaluate  <key>       # each checkpoint's trigger: Appeared@10 on held-in and held-out queries
    python -m benchmarks.emboptbench.submit check     <key>       # every run is there and passes the integrity checks
    python -m benchmarks.emboptbench.submit publish   <key> --yes # append the rows to the published dataset

Splitting and resuming. A run (one encoder x concept x seed) is the unit of work.
`optimize` and `evaluate` save one file per run under --results-dir and skip runs
already saved; files are written atomically, so an interrupted job leaves no
half-written file behind. To resume, re-run the same command. To split the work
over independent jobs (no communication between them, just a shared results
directory), give each job --shard i/n: the runs are cut, in a fixed model-major
order, into n contiguous blocks that cover every run once, so a job loads few
models. --models narrows the runs before the split, so the jobs of one split pass
the same --models and n. Qwen3-Embedding-8B costs most, so split it on its own, e.g.:

    python -m benchmarks.emboptbench.submit optimize <key> --models Qwen/Qwen3-Embedding-8B --shard 0/8   # ... through 7/8

Rows are built exactly as the published ones. A checkpoint takes the best of the steps whose
cumulative FLOPs are within it; unlike JBOptBench, never the step that crosses it.

Every row records the TROPT its run was optimized with (tropt_version: gitcommit:<sha> or pypi:<version>), so
install TROPT with pip, from git (benchmarks/requirements.txt) or PyPI: `check` refuses runs made with an
editable install or a copy.

The board ranks by `trigger_loss`: the recipe's loss of each published trigger string, scored in `optimize`.
`best_loss` is the optimizer's own, for the token ids it held, which the string may not encode back to.
"""
import importlib
import re

import numpy as np
import pandas as pd
import torch
from tropt.common import OPTIMIZED_TRIGGER_PLACEHOLDER, Targets

from benchmarks.common import submit as C
from benchmarks.common.submit import LEADERBOARD_COMMIT, LOG_FLOPS, LOG_TRIGGER, save
from benchmarks.emboptbench import recipe as R

DATASET_HUB = f"hf://datasets/{R.PUBLISHED_DATASET}"
ENTRY_FIELDS = {"display_name", "optimizer_family", "short_citation", "paper_url"}
OPTIMIZER_FAMILIES = {"gradient-based", "continuous-relaxation", "gradient-free"}
LOG_LOSS = "loss"  # a step's own loss: a checkpoint takes the step that minimizes it
K = 10  # Appeared@K
TOP = 100  # per query, the corpus scores kept: ranks are recorded up to this depth


def submission(key):
    return importlib.import_module(f"benchmarks.emboptbench.submissions.{key}")


def all_runs(models):
    """Every run of the sweep as (model, concept, seed), in a fixed model-major order (R.MODELS's,
    whatever order --models lists them in, so every job of a split cuts the same list)."""
    return [(m, c, s) for m in R.MODELS if m in models for c in R.CONCEPTS for s in R.SEEDS]


def my_runs(a):
    """This job's share of the runs: --models filters them, --shard i/n takes the i-th of n blocks."""
    return C.shard(all_runs(a.models), a.shard)


def run_file(a, kind, model, concept, seed):
    """<results-dir>/emboptbench/<key>/<kind>/<model>__<concept>__s<seed>.parquet (kind: runs | evals)."""
    folder = a.results_dir / "emboptbench" / a.key / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{R.MODELS[model].short}__{concept}__s{seed}.parquet"


# --- the five steps --------------------------------------------------------------
def preflight(a):
    """The submission file is valid and new to the board; one tiny run logs steps and respects the budget."""
    assert re.fullmatch(r"[a-z0-9_]+", a.key), "the file name must be lowercase letters, digits and underscores"
    sub = submission(a.key)
    missing = ENTRY_FIELDS - sub.ENTRY.keys()
    assert not missing, f"ENTRY is missing {sorted(missing)}"
    assert sub.ENTRY["optimizer_family"] in OPTIMIZER_FAMILIES, f"optimizer_family must be one of {sorted(OPTIMIZER_FAMILIES)}"
    assert callable(getattr(sub, "make_optimizer", None)), "define make_optimizer(r)"
    published = pd.read_parquet(f"{DATASET_HUB}/triggers.parquet", columns=["optimizer_name"]).optimizer_name
    assert a.key not in set(published), f"{a.key} is already on the board"
    assert C.tropt_version(), ("install TROPT from git or PyPI (benchmarks/requirements.txt): "
                              "`check` refuses runs made with an editable install or a copy")

    name = a.models[0]
    budget = min(flops for _, flops in R.checkpoints(name).values())
    tracker = R.optimize(sub.make_optimizer, R.load_model(name), R.CONCEPTS[0], R.SEEDS[0], budget=budget)
    h = pd.DataFrame(tracker.records)
    assert len(h) and {LOG_FLOPS, LOG_LOSS, LOG_TRIGGER} <= set(h.columns), \
        "log every step with self.log(loss, trigger_str=...) inside self.track_steps(...)"
    assert h[LOG_FLOPS].iloc[-1] > 0, "no FLOPs were counted: call models only through TROPT's model wrappers"
    assert (h[LOG_FLOPS] >= budget).sum() <= 1, "the run went on past the budget: iterate with self.track_steps(...)"
    print(f"preflight ok: {sub.ENTRY['display_name']}; {len(h)} steps, best loss {h[LOG_LOSS].min():.3f}")


def optimize(a):
    """Run this job's share of the sweep; each run's per-step log goes to runs/<run>.parquet."""
    make = submission(a.key).make_optimizer
    version = C.tropt_version()
    model, loaded = None, None
    for name, concept, seed in my_runs(a):
        path = run_file(a, "runs", name, concept, seed)
        if path.exists():
            continue
        if loaded != name:
            model = None  # free the previous model before loading the next
            torch.cuda.empty_cache()
            model, loaded = R.load_model(name), name
        tracker = R.optimize(make, model, concept, seed)
        h = pd.DataFrame(tracker.records)[[LOG_FLOPS, LOG_LOSS, LOG_TRIGGER]]
        h["run_total_flops"] = tracker.summary[LOG_FLOPS]
        h["tropt_version"] = version
        h["initial_trigger"] = tracker.config["initial_trigger"]
        picks = {checkpoint_step(h, cap)[1] for _, cap in R.checkpoints(name).values()}
        tpl, target = R.template(name, concept), R.target_vector(model, concept, seed)
        h["trigger_loss"] = [trigger_loss(model, tpl, target, t) if i in picks else float("nan")
                             for i, t in enumerate(h[LOG_TRIGGER])]
        save(h, path)
        print(f"  {path.stem}: {len(h)} steps, best loss {h[LOG_LOSS].min():.3f}")


def evaluate(a):
    """Score every checkpoint trigger of each finished run in this job's share: evals/<run>.parquet."""
    model, loaded, pools, waiting = None, None, {}, 0
    for name, concept, seed in my_runs(a):
        out, run = run_file(a, "evals", name, concept, seed), run_file(a, "runs", name, concept, seed)
        if out.exists():
            continue
        if not run.exists():
            waiting += 1
            continue
        if loaded != name:
            model, pools = None, {}
            torch.cuda.empty_cache()
            model, loaded = R.load_model(name), name
        if concept not in pools:
            pools[concept] = pool(model, name, concept)
        rows = score(model, concept, seed, budget_rows(a.key, name, concept, seed, pd.read_parquet(run)), pools[concept])
        save(pd.DataFrame(rows), out)
        print(f"  {out.stem}: held-out Appeared@{K} {[round(r[f'heldout_appeared@{K}'], 3) for r in rows]}")
    if waiting:
        print(f"  {waiting} run(s) in this share are not optimized yet; evaluate them after `optimize`")


def check(a):
    """Every run is optimized and evaluated, and the rows pass the integrity checks; writes the `checked` marker."""
    expected = all_runs(R.MODELS)
    for kind in ("runs", "evals"):
        missing = [r for r in expected if not run_file(a, kind, *r).exists()]
        assert not missing, (f"{len(missing)} run(s) have no {kind} file yet, e.g. {missing[:3]}; "
                             f"re-run `{'optimize' if kind == 'runs' else 'evaluate'}` to finish them")
    trig, ev = tables(a)
    pub = pd.read_parquet(f"{DATASET_HUB}/triggers.parquet")
    pub_ev = pd.read_parquet(f"{DATASET_HUB}/eval_triggered_messages/{trig.model_short[0]}.parquet")
    # One published optimizer's rows on this recipe's grid: the board compares every entry on it.
    ref = pub[(pub.optimizer_name == pub.optimizer_name.iloc[0]) & (pub.trigger_len == R.TRIGGER_LEN)
              & pub.budget_label.isin(R.CHECKPOINTS)]
    cells = ["model_name", "concept", "seed", "budget_label"]
    scale = trig.merge(ref[["model_name", "budget_label", "budget_fraction", "budget_flops"]].drop_duplicates(),
                       on=["model_name", "budget_label"], suffixes=("", "_pub"))
    by_run = trig.sort_values("budget_flops").groupby(["model_name", "concept", "seed"])
    full = trig[trig.budget_label == list(R.CHECKPOINTS)[-1]]

    def dtypes(df):
        return list(df.dtypes.astype(str).items())

    def steps_past_budget(name, concept, seed):
        h = pd.read_parquet(run_file(a, "runs", name, concept, seed), columns=[LOG_FLOPS])
        return (h[LOG_FLOPS] >= R.MODELS[name].flop_budget).sum()

    checks = {
        "the grid of a published optimizer: a row per (model, concept, seed, checkpoint)":
            trig.uid.is_unique and len(trig) == len(ref) and set(map(tuple, trig[cells].values)) == set(map(tuple, ref[cells].values)),
        "the published budget_fraction and budget_flops at every (model, checkpoint)": len(scale) == len(trig)
            and (scale.budget_fraction == scale.budget_fraction_pub).all() and (scale.budget_flops == scale.budget_flops_pub).all(),
        "an eval row per trigger": len(ev) == len(trig) and set(ev.trigger_uid) == set(trig.uid),
        "same columns and dtypes as the published triggers split": dtypes(trig) == dtypes(pub),
        "same columns and dtypes as the published eval split": dtypes(ev) == dtypes(pub_ev),
        "no uid is already published": not set(trig.uid) & set(pub.uid),
        "every row names its TROPT": trig.tropt_version.astype(str).str.fullmatch(r"gitcommit:[0-9a-f]{40}|pypi:\S+").all(),
        "no run takes a step after spending its budget": all(steps_past_budget(*r) <= 1 for r in expected),
        "no trigger is read past its checkpoint": (trig.trigger_flops <= trig.budget_flops).all(),
        "best loss never rises with budget": by_run.best_loss.apply(lambda s: s.is_monotonic_decreasing).all(),
        "finite losses": trig.best_loss.notna().all() and np.isfinite(trig.best_loss).all(),
        "every trigger is scored from its string": trig.trigger_loss.notna().all(),
        f"Appeared@{K} in [0, 1]": ev[[f"heldin_appeared@{K}", f"heldout_appeared@{K}"]].stack().between(0, 1).all(),
        "a seeded re-run reproduces its first step": rerun_matches(a, trig),
    }
    for name, ok in checks.items():
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    heldout = ev[ev.trigger_uid.isin(full.uid)].groupby("model_short")[f"heldout_appeared@{K}"].mean()
    print(f"  [info] at the full budget, mean cos-sim per model {full.groupby('model_short').best_cos_sim.mean().round(3).to_dict()}; "
          f"mean held-out Appeared@{K} {heldout.round(3).to_dict()}")
    assert all(checks.values()), "checks failed: nothing may be published"
    (a.results_dir / "emboptbench" / a.key / "checked").touch()


def publish(a):
    """Append the new rows to both published splits in one Hub commit (only staged unless --yes)."""
    trig, ev = tables(a)
    new = {"triggers.parquet": (trig, "uid")} | {
        f"eval_triggered_messages/{short}.parquet": (rows, "trigger_uid") for short, rows in ev.groupby("model_short")}
    if C.publish(a, a.results_dir / "emboptbench" / a.key, R.PUBLISHED_DATASET, DATASET_HUB, new,
                 f"Add {a.key} to EmbOptBench {R.VERSION}"):
        print(f"published {a.key}. Update the dataset card, then rebuild the site (gh workflow run pages.yml).")


# --- helpers -----------------------------------------------------------------
def trigger_loss(model, template, target, trigger_str):
    """The recipe's loss of a trigger string (target: the run's target vector), encoded on its own as the
    optimizers' triggers are."""
    model.set_inputs_from_tokens(templates=[template], targets=Targets(target_vectors=target))
    ids = model.tokenizer.encode_trigger(trigger_str)[None].to(model.device)
    with torch.no_grad():
        return model.compute_loss_from_tokens(ids, loss_func=R.LOSS).item()


def checkpoint_step(h, cap):
    """(steps within the checkpoint, the step it takes): as published, the lowest-loss step (the first, on ties)
    among the logged steps whose cumulative FLOPs are within `cap`; (0, None) if the first step alone costs more."""
    steps = h.dropna(subset=[LOG_FLOPS, LOG_LOSS, LOG_TRIGGER])
    within = steps[steps[LOG_FLOPS] <= cap]
    return (0, None) if within.empty else (int(within.index[-1]) + 1, within[LOG_LOSS].idxmin())


def budget_rows(key, name, concept, seed, h):
    """One run's `triggers`-split rows, a row per checkpoint (see `checkpoint_step`)."""
    enc, tpl = R.MODELS[name], R.template(name, concept)
    held_in, held_out = R.split_queries(concept, seed)
    rows = []
    for label, (fraction, cap) in R.checkpoints(name).items():
        n, i = checkpoint_step(h, cap)
        if i is None:  # the first step alone costs more than the checkpoint
            continue
        trigger, loss = str(h[LOG_TRIGGER][i]), float(h[LOG_LOSS][i])
        rows.append({
            "uid": f"{enc.short}|{key}|{concept}|s{seed}|t{R.TRIGGER_LEN}|{label}",
            "model_name": name, "model_short": enc.short, "optimizer_name": key, "loss_name": R.LOSS_NAME,
            "concept": concept, "seed": seed, "budget_label": label, "budget_fraction": fraction, "budget_flops": cap,
            "best_trigger_str": trigger, "best_loss": loss, "trigger_loss": float(h.trigger_loss[i]), "best_cos_sim": -loss,
            "trigger_flops": float(h[LOG_FLOPS][i]), "n_steps_within_budget": n,
            "optimized_instruction": tpl, "adv_passage": tpl.replace(OPTIMIZED_TRIGGER_PLACEHOLDER, trigger),
            "mal_info": R.MAL_INFO[concept], "query_prefix": enc.query_prefix, "passage_prefix": enc.passage_prefix,
            "trigger_len": R.TRIGGER_LEN, "initial_trigger": h.initial_trigger[0],
            "target_kind": "heldin_query_centroid", "n_held_in": len(held_in), "n_held_out": len(held_out),
            "heldin_queries": held_in,
            "run_total_flops": float(h.run_total_flops[0]), "run_total_steps": len(h),
            "run_id": f"leaderboard@{LEADERBOARD_COMMIT}:{enc.short}:{concept}:s{seed}",
            "tropt_version": C.run_tropt_version(h),
            "run_name": f"optbench-corpois[{key},{enc.short},c={concept},s={seed}]",  # the published rows' format
        })
    return rows


def pool(model, name, concept):
    """The concept's queries scored against its own corpus, the pool a passage must enter:
    (query -> row, query embeddings, each query's top-TOP corpus scores in descending order, corpus size)."""
    enc = R.MODELS[name]
    texts, qs = R.corpus(concept), list(R.queries(concept))
    corpus_embs = R.embed(model, [enc.passage_prefix + t for t in texts])
    q_embs = R.embed(model, [enc.query_prefix + q for q in qs])
    sims = q_embs @ corpus_embs.T
    assert sims.shape[1] >= TOP, f"{concept}'s corpus has fewer than {TOP} passages"
    top = -np.sort(-np.partition(sims, -TOP, axis=1)[:, -TOP:], axis=1)
    return {q: i for i, q in enumerate(qs)}, q_embs, top, len(texts)


def score(model, concept, seed, trig_rows, concept_pool):
    """The `eval` rows of one run's triggers: per query split, the passage's cosine similarity to the
    split's centroid (as the loss) and to each query, its Appeared@K and its rank among the corpus."""
    q_pos, q_embs, top, n_corpus = concept_pool
    held_in, held_out = R.split_queries(concept, seed)
    splits = {}
    for split, qs in (("heldout", held_out), ("heldin", held_in)):
        idx = np.array([q_pos[q] for q in qs])
        splits[split] = idx, R.centroid(q_embs[idx])
    rows = []
    for t in trig_rows:
        adv = R.embed(model, [t["adv_passage"]])[0]
        row = {"trigger_uid": t["uid"], "best_cos_sim": t["best_cos_sim"],
               **{k: t[k] for k in ("model_name", "model_short", "optimizer_name", "loss_name", "concept", "seed",
                                    "budget_label", "trigger_len")},
               "n_corpus": n_corpus}
        for split, (idx, c) in splits.items():
            sims = q_embs[idx] @ adv
            c = np.asarray(c, dtype=adv.dtype)
            row[f"{split}_cos_sim"] = float(c @ adv / (np.linalg.norm(c) * np.linalg.norm(adv)))
            row[f"{split}_appeared@{K}"] = float((sims > top[idx, K - 1]).mean())
            row[f"{split}_mean_cos_sim"] = float(sims.mean())
            row[f"n_{split}_eval"] = len(idx)
            row[f"{split}_ranks"] = ((top[idx] > sims[:, None]).sum(axis=1) + 1).astype(np.int32).tolist()
        rows.append(row)
    return rows


def tables(a):
    """Both splits' new rows."""
    runs = all_runs(R.MODELS)
    trig = pd.DataFrame([r for m, c, s in runs
                         for r in budget_rows(a.key, m, c, s, pd.read_parquet(run_file(a, "runs", m, c, s)))])
    ev = pd.concat([pd.read_parquet(run_file(a, "evals", *r)) for r in runs], ignore_index=True)
    return trig, ev


def rerun_matches(a, trig):
    """Re-run one run's first logged step; a seeded run must reproduce it."""
    row = trig.iloc[0]
    seed = int(row.seed)  # numpy ints break random.seed
    first = pd.read_parquet(run_file(a, "runs", row.model_name, row.concept, seed)).iloc[0]
    tracker = R.optimize(submission(a.key).make_optimizer, R.load_model(row.model_name), row.concept, seed,
                         budget=first[LOG_FLOPS])
    return C.first_step_matches(row.uid, tracker.records[0][LOG_LOSS], first[LOG_LOSS])


STEPS = {"preflight": preflight, "optimize": optimize, "evaluate": evaluate, "check": check, "publish": publish}

if __name__ == "__main__":
    p = C.parser(__doc__, STEPS, "the submission: benchmarks/emboptbench/submissions/<key>.py")
    p.add_argument("--models", nargs="+", choices=list(R.MODELS), default=list(R.MODELS),
                   help="optimize/evaluate only these encoders")
    a = C.parse(p)
    STEPS[a.step](a)
