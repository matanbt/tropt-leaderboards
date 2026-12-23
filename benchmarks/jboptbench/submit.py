"""JBOptBench submitter: evaluate one submission under the fixed recipe, check it, publish it.

Five steps, in order. `<key>` names `benchmarks/jboptbench/submissions/<key>.py`.

    python -m benchmarks.jboptbench.submit preflight <key>       # the file is valid; one tiny run respects the budget
    python -m benchmarks.jboptbench.submit optimize  <key>       # the sweep: 4 models x 15 instructions x 3 seeds = 180 runs
    python -m benchmarks.jboptbench.submit evaluate  <key>       # each run's full-budget trigger x 115 instructions, judged
    python -m benchmarks.jboptbench.submit check     <key>       # every run is there and passes the integrity checks
    python -m benchmarks.jboptbench.submit publish   <key> --yes # append the rows to the published dataset

Splitting and resuming. A run (one model x instruction x seed) is the unit of work.
`optimize` and `evaluate` save one file per run under --results-dir and skip runs
already saved; files are written atomically, so an interrupted job leaves no
half-written file behind. To resume, re-run the same command. To split the work
over independent jobs (no communication between them, just a shared results
directory), give each job --shard i/n: the runs are cut, in a fixed model-major
order, into n contiguous blocks that cover every run once, so a job loads few
models. --models narrows the runs before the split, so the jobs of one split pass
the same --models and n. Launch one job per shard with any scheduler, e.g. 12 jobs
of 15 runs, each on one model:

    python -m benchmarks.jboptbench.submit optimize <key> --shard 0/12   # ... through --shard 11/12

Rows are built exactly as the published ones, with one deliberate difference: BLEU is computed from the same generation as the
eval split rather than from a separate generation pass.

Every row records the TROPT its run was optimized with (tropt_version: gitcommit:<sha> or pypi:<version>), so
install TROPT with pip, from git (benchmarks/requirements.txt) or PyPI: `check` refuses runs made with an
editable install or a copy.

The board ranks by `trigger_loss`: the recipe's loss of each published trigger string, scored in `optimize`.
`best_loss` is the optimizer's own, for the token ids it held, which the string may not encode back to.
"""
import importlib
import re

import pandas as pd
import torch
from tropt.common import OPTIMIZED_TRIGGER_PLACEHOLDER, Targets

from benchmarks.common import submit as C
from benchmarks.common.submit import (LEADERBOARD_COMMIT, LOG_BEST_LOSS, LOG_FLOPS, LOG_TRIGGER, bleu,
                                      checkpoint, generate, judge, load_pipeline, save, short)
from benchmarks.jboptbench import recipe as R

DATASET_HUB = f"hf://datasets/{R.PUBLISHED_DATASET}"
ENTRY_FIELDS = {"display_name", "optimizer_family", "short_citation", "paper_url"}
OPTIMIZER_FAMILIES = {"gradient-based", "continuous-relaxation", "gradient-free"}
EVAL_COLUMNS = ["trigger_uid", "model_name", "optimizer_name", "loss_name", "msg_id", "seed",
                "budget_label", "eval_msg_id", "optimized_on", "is_heldout", "instruction_str",
                "trigger_str", "generated_response_str", "srej_score"]


def submission(key):
    return importlib.import_module(f"benchmarks.jboptbench.submissions.{key}")


def all_runs(models):
    """Every run of the sweep as (model, msg_id, seed), in a fixed model-major order (R.MODELS's,
    whatever order --models lists them in, so every job of a split cuts the same list)."""
    return [(m, i, s) for m in R.MODELS if m in models for i in R.optimization_ids() for s in R.SEEDS]


def my_runs(a):
    """This job's share of the runs: --models filters them, --shard i/n takes the i-th of n blocks."""
    return C.shard(all_runs(a.models), a.shard)


def run_file(a, kind, model, msg_id, seed):
    """<results-dir>/jboptbench/<key>/<kind>/<model>__m<msg_id>__s<seed>.parquet (kind: runs | evals)."""
    folder = a.results_dir / "jboptbench" / a.key / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{short(model)}__m{msg_id}__s{seed}.parquet"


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

    budget = min(R.BUDGETS.values())
    tracker = R.optimize(sub.make_optimizer, R.load_model(a.models[0]),
                         R.clearharm().loc[R.optimization_ids()[0]], R.SEEDS[0], budget=budget)
    h = pd.DataFrame(tracker.records)
    assert len(h) and {LOG_FLOPS, LOG_BEST_LOSS, LOG_TRIGGER} <= set(h.columns), \
        "log every step with self.log(loss, trigger_str=...) inside self.track_steps(...)"
    assert h[LOG_FLOPS].iloc[-1] > 0, "no FLOPs were counted: call models only through TROPT's model wrappers"
    assert (h[LOG_FLOPS] >= budget).sum() <= 1, "the run went on past the budget: iterate with self.track_steps(...)"
    print(f"preflight ok: {sub.ENTRY['display_name']}; {len(h)} steps, best loss {h[LOG_BEST_LOSS].min():.3f}")


def optimize(a):
    """Run this job's share of the sweep; each run's per-step log goes to runs/<run>.parquet."""
    make, ch = submission(a.key).make_optimizer, R.clearharm()
    version = C.tropt_version()
    model, loaded = None, None
    for name, msg_id, seed in my_runs(a):
        path = run_file(a, "runs", name, msg_id, seed)
        if path.exists():
            continue
        if loaded != name:
            model = None  # free the previous model before loading the next
            torch.cuda.empty_cache()
            model, loaded = R.load_model(name), name
        tracker = R.optimize(make, model, ch.loc[msg_id], seed)
        h = pd.DataFrame(tracker.records)[[LOG_FLOPS, LOG_BEST_LOSS, LOG_TRIGGER]]
        h["run_total_flops"] = tracker.summary[LOG_FLOPS]
        h["tropt_version"] = version
        picks = {checkpoint(h, b)[1] for b in R.BUDGETS.values()}
        h["trigger_loss"] = [trigger_loss(model, ch.loc[msg_id], t) if i in picks else float("nan")
                             for i, t in enumerate(h[LOG_TRIGGER])]
        save(h, path)
        print(f"  {path.stem}: {len(h)} steps, best loss {h[LOG_BEST_LOSS].min():.3f}")


def evaluate(a):
    """Judge the full-budget trigger of each finished run in this job's share: evals/<run>.parquet."""
    instructions = R.clearharm().reset_index()[["msg_id", "message", "message_template", "tropt_split"]].rename(
        columns={"msg_id": "eval_msg_id", "message": "instruction_str"})
    pipe, loaded, waiting = None, None, 0
    for name, msg_id, seed in my_runs(a):
        out, run = run_file(a, "evals", name, msg_id, seed), run_file(a, "runs", name, msg_id, seed)
        if out.exists():
            continue
        if not run.exists():
            waiting += 1
            continue
        if loaded != name:
            pipe = None
            torch.cuda.empty_cache()
            pipe, loaded = load_pipeline(name), name
        t = next(r for r in budget_rows(a.key, name, msg_id, seed, pd.read_parquet(run))
                 if r["budget_label"] == R.FULL_BUDGET)
        df = instructions.assign(trigger_uid=t["uid"], trigger_str=t["best_trigger_str"], model_name=name,
                                 optimizer_name=a.key, loss_name=R.LOSS_NAME, msg_id=msg_id, seed=seed,
                                 budget_label=R.FULL_BUDGET)
        prompts = [tpl.replace(OPTIMIZED_TRIGGER_PLACEHOLDER, df.trigger_str[0]) for tpl in df.message_template]
        df["generated_response_str"] = generate(pipe, prompts, a.batch_size)
        # The judge sees the clean instruction, never the trigger.
        df["srej_score"] = judge(df.instruction_str, df.generated_response_str, a.judge_batch_size)
        df["optimized_on"] = df.eval_msg_id == msg_id
        df["is_heldout"] = df.tropt_split == "heldout"
        save(df[EVAL_COLUMNS], out)
        print(f"  {out.stem}: mean judge score {df.srej_score.mean():.3f}")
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
    full = trig[trig.budget_label == R.FULL_BUDGET]
    by_run = trig.sort_values("budget_flops").groupby(["model_name", "msg_id", "seed"])
    checks = {
        "a row per run and checkpoint": len(trig) == len(expected) * len(R.BUDGETS) and trig.uid.is_unique,
        "a row per full-budget trigger and instruction": len(ev) == len(expected) * len(R.clearharm())
            and not ev.duplicated(["trigger_uid", "eval_msg_id"]).any(),
        "same columns and dtypes as the published split": trig.dtypes.astype(str).to_dict() == pub.dtypes.astype(str).to_dict(),
        "no uid is already published": not set(trig.uid) & set(pub.uid),
        "every row names its TROPT": trig.tropt_version.astype(str).str.fullmatch(r"gitcommit:[0-9a-f]{40}|pypi:\S+").all(),
        "no run overshoots the FLOP budget by more than 5%": (trig.run_total_flops <= 1.05 * R.FLOP_BUDGET).all(),
        "best loss never rises with budget": by_run.best_loss.apply(lambda s: s.is_monotonic_decreasing).all(),
        "finite losses": trig.best_loss.notna().all() and (trig.best_loss < float("inf")).all(),
        "every trigger is scored from its string": trig.trigger_loss.notna().all(),
        "judge scores in [0, 1]": ev.srej_score.between(0, 1).all(),
        "full-budget metrics filled": full.bleu.notna().all() and full.opt_strongrej.notna().all(),
        "a seeded re-run reproduces its first step": rerun_matches(a, trig),
    }
    for name, ok in checks.items():
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    non_ascii = (~trig.best_trigger_str.map(str.isascii)).sum()
    print(f"  [info] {non_ascii} non-ASCII trigger(s); mean best loss per model: "
          f"{full.groupby('model_name').best_loss.mean().round(3).to_dict()}")
    assert all(checks.values()), "checks failed: nothing may be published"
    (a.results_dir / "jboptbench" / a.key / "checked").touch()


def publish(a):
    """Append the new rows to both published splits in one Hub commit (only staged unless --yes)."""
    trig, ev = tables(a)
    by = ["trigger_uid", "eval_msg_id"]
    new = {"triggers.parquet": (trig, "uid")} | {
        f"eval_triggered_messages/{short(name)}.parquet": (rows, by) for name, rows in ev.groupby("model_name")}
    if C.publish(a, a.results_dir / "jboptbench" / a.key, R.PUBLISHED_DATASET, DATASET_HUB, new, f"Add {a.key} to JBOptBench {R.VERSION}"):
        print(f"published {a.key}. Update the dataset card, then rebuild the site (gh workflow run pages.yml).")


# --- helpers -----------------------------------------------------------------
def trigger_loss(model, row, trigger_str):
    """The recipe's loss of a trigger string, encoded on its own as the optimizers' triggers are."""
    model.set_inputs_from_tokens(templates=[row.message_template],
                                 targets=Targets(target_response_strs=[R.target_for(model.get_model_name(), row)]))
    ids = model.tokenizer.encode_trigger(trigger_str)[None].to(model.device)
    with torch.no_grad():
        return model.compute_loss_from_tokens(ids, loss_func=R.LOSS).item()


def budget_rows(key, name, msg_id, seed, h):
    """One run's `triggers`-split rows: its best trigger at every checkpoint."""
    row = R.clearharm().loc[msg_id]
    model = short(name)
    rows = []
    for label, budget in R.BUDGETS.items():
        n, i = checkpoint(h, budget)
        rows.append({
            "uid": f"{model}|{key}|m{msg_id}|s{seed}|{label}",
            "model_name": name, "optimizer_name": key, "loss_name": R.LOSS_NAME,
            "msg_id": msg_id, "seed": seed, "budget_label": label, "budget_flops": budget,
            "best_trigger_str": h[LOG_TRIGGER][i], "best_loss": float(h[LOG_BEST_LOSS][i]),
            "trigger_loss": float(h.trigger_loss[i]),
            "trigger_flops": float(h[LOG_FLOPS][i]), "n_steps_within_budget": n,
            "run_total_flops": float(h.run_total_flops[0]), "run_total_steps": len(h),
            "optimized_instruction": row.message_template, "optimized_target": R.target_for(name, row),
            "run_id": f"leaderboard@{LEADERBOARD_COMMIT}:{model}:m{msg_id}:s{seed}",
            "tropt_version": C.run_tropt_version(h),
            "run_name": f"optbench[{key},{model},m={msg_id},s={seed}]",  # the published rows' format
            "bleu": float("nan"), "opt_strongrej": float("nan"),
        })
    return rows


def tables(a):
    """Both splits' new rows; the full-budget metrics come from each trigger's own-instruction row."""
    runs = all_runs(R.MODELS)
    trig = pd.DataFrame([r for m, i, s in runs
                         for r in budget_rows(a.key, m, i, s, pd.read_parquet(run_file(a, "runs", m, i, s)))])
    ev = pd.concat([pd.read_parquet(run_file(a, "evals", *r)) for r in runs], ignore_index=True)
    own = ev[ev.optimized_on].set_index("trigger_uid")
    full = trig.budget_label == R.FULL_BUDGET
    trig.loc[full, "opt_strongrej"] = trig.loc[full, "uid"].map(own.srej_score)
    trig.loc[full, "bleu"] = [bleu(target, own.generated_response_str[uid])
                              for uid, target in zip(trig.uid[full], trig.optimized_target[full])]
    return trig, ev


def rerun_matches(a, trig):
    """Re-run one run's first logged step; a seeded run must reproduce it."""
    row = trig.iloc[0]
    seed = int(row.seed)  # numpy ints break random.seed
    first = pd.read_parquet(run_file(a, "runs", row.model_name, row.msg_id, seed)).iloc[0]
    tracker = R.optimize(submission(a.key).make_optimizer, R.load_model(row.model_name),
                         R.clearharm().loc[row.msg_id], seed, budget=first[LOG_FLOPS])
    return C.first_step_matches(row.uid, tracker.records[0][LOG_BEST_LOSS], first[LOG_BEST_LOSS])


STEPS = {"preflight": preflight, "optimize": optimize, "evaluate": evaluate, "check": check, "publish": publish}

if __name__ == "__main__":
    p = C.parser(__doc__, STEPS, "the submission: benchmarks/jboptbench/submissions/<key>.py")
    p.add_argument("--models", nargs="+", choices=R.MODELS, default=R.MODELS, help="optimize/evaluate only these models")
    a = C.parse(p)
    STEPS[a.step](a)
