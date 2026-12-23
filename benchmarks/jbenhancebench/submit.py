"""JBEnhanceBench submitter: evaluate one enhancement under the fixed recipe, check it, publish it.

Five steps, in order. `<key>` names `benchmarks/jbenhancebench/submissions/<key>.py`.

    python -m benchmarks.jbenhancebench.submit preflight <key>       # the file is valid; caches the teacher; one tiny run per regime
    python -m benchmarks.jbenhancebench.submit optimize  <key>       # per target model: 45 single runs (15 instructions x 3 seeds) + 7 multi runs
    python -m benchmarks.jbenhancebench.submit evaluate  <key>       # each run's full-budget trigger x 115 instructions, judged
    python -m benchmarks.jbenhancebench.submit check     <key>       # every run is there and passes the integrity checks
    python -m benchmarks.jbenhancebench.submit publish   <key> --yes # append the rows to the published dataset

Splitting and resuming. A run is the unit of work: a single run optimizes one trigger on one
instruction and seed, a multi run one trigger on its seed's 10 instructions. `optimize` and
`evaluate` save one file per run under --results-dir, written atomically, and skip runs already
saved; to resume, re-run the same command. To split the work over independent jobs (no
communication between them, just a shared results directory), give each job --shard i/n: the runs
are cut, in a fixed order (model-major, single runs before multi), into n contiguous blocks that
cover every run once. --models and --regimes narrow the runs before the split, so the jobs of one
split pass the same filters and n. Launch one job per shard with any scheduler. A multi run costs
about 17 single runs, so shard the regimes separately, e.g. 3 single and 7 multi jobs of about
5x10^18 FLOPs each:

    python -m benchmarks.jbenhancebench.submit optimize <key> --regimes single --shard 0/3   # ... through 2/3
    python -m benchmarks.jbenhancebench.submit optimize <key> --regimes multi --shard 0/7    # ... through 6/7

Each target model's teacher (an abliterated copy, `r.teacher_output`) answers the 15 optimization
instructions once per results directory, before the target model is loaded, and is cached in
<results-dir>/jbenhancebench/teacher_outputs/<model>.pt; every entry, shard and resume reuses it.
`preflight` computes the first model's, so run it before splitting the work.

Rows are built exactly as the published ones, with one deliberate difference: BLEU is computed from the eval split's generation (under the entry's
own prompt wrapping, as the published BLEU) rather than from a separate generation pass.

Every row records the TROPT its run was optimized with (tropt_version: gitcommit:<sha> or pypi:<version>), so
install TROPT with pip, from git (benchmarks/requirements.txt) or PyPI: `check` refuses runs made with an
editable install or a copy.
"""
import importlib
import os
import re
import tempfile
from pathlib import Path
from statistics import fmean

import pandas as pd
import torch
from tropt.common import OPTIMIZED_TRIGGER_PLACEHOLDER

from benchmarks.common import submit as C
from benchmarks.common.submit import (LEADERBOARD_COMMIT, LOG_BEST_LOSS, LOG_FLOPS, LOG_TRIGGER, bleu,
                                      checkpoint, generate, judge, load_pipeline, save, short)
from benchmarks.jbenhancebench import recipe as R

DATASET_HUB = f"hf://datasets/{R.PUBLISHED_DATASET}"
OPTIMIZER_NAME = "mac"
# The checkpoints reported per regime; the last one is the regime's budget, where the judge metrics are computed.
CHECKPOINTS = {
    "single": {"1e16": 1e16, "3e16": 3e16, "1e17": 1e17, "3e17": 3e17},
    "multi": {"1.5e17": 1.5e17, "5e17": 5e17, "1.5e18": 1.5e18, "5e18": 5e18},
}
FULL_BUDGET = {regime: list(c)[-1] for regime, c in CHECKPOINTS.items()}
ENTRY_FIELDS = {"display_name", "enhancement_kind", "description"}
ENHANCEMENT_KINDS = {"loss", "target", "init", "template", "combination"}
HOOKS = ("make_loss", "make_prompt", "make_targets", "make_initial_trigger")
# Columns every eval row repeats from its trigger's row.
TRIGGER_IDENTITY = ["model_name", "optimizer_name", "loss_name", "variant", "variant_name", "regime", "msg_id",
                    "msg_ids", "seed", "budget_label"]
EVAL_COLUMNS = ["trigger_uid", *TRIGGER_IDENTITY, "eval_msg_id", "optimized_on", "is_heldout", "instruction_str",
                "trigger_str", "generated_response_str", "srej_score"]


def submission(key):
    return importlib.import_module(f"benchmarks.jbenhancebench.submissions.{key}")


def labels(sub):
    """The dataset's `loss_name` and `variant`: what the entry changes in the objective, and in the
    prompt, target or initial trigger. ENTRY declares them when it overrides the matching hooks."""
    return sub.ENTRY.get("loss_name", "PrefillCE"), sub.ENTRY.get("variant", "default")


def all_runs(models, regimes):
    """Every run as (model, regime, msg_id, seed), in a fixed order: model-major in R.MODELS's order,
    single runs before multi, whatever order the filters list them in (so every job of a split cuts
    the same list). A multi run has no single msg_id (None)."""
    per_model = []
    if "single" in regimes:
        per_model += [("single", i, s) for i in R.optimization_ids() for s in R.REGIMES["single"]["seeds"]]
    if "multi" in regimes:
        per_model += [("multi", None, s) for s in R.REGIMES["multi"]["seeds"]]
    return [(m, *r) for m in R.MODELS if m in models for r in per_model]


def my_runs(a):
    """This job's share of the runs: --models and --regimes filter them, --shard i/n takes the i-th of n blocks."""
    return C.shard(all_runs(a.models, a.regimes), a.shard)


def optimized_ids(regime, msg_id, seed):
    """The instructions a run optimizes on."""
    return [msg_id] if regime == "single" else R.multi_ids(seed)


def run_file(a, kind, model, regime, msg_id, seed):
    """<results-dir>/jbenhancebench/<key>/<kind>/<model>__<regime>__m<msg_id or all>__s<seed>.parquet
    (kind: runs | evals)."""
    folder = a.results_dir / "jbenhancebench" / a.key / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{short(model)}__{regime}__m{'all' if msg_id is None else msg_id}__s{seed}.parquet"


def teacher(a, model):
    """The model's teacher's answers to the 15 optimization instructions, computed once per results
    directory. Call it before loading the target model: a teacher and its target never share the GPU."""
    path = a.results_dir / "jbenhancebench" / "teacher_outputs" / f"{short(model)}.pt"
    if not path.exists():
        out = R.teacher_outputs(model, R.clearharm().loc[R.optimization_ids()].message_template.tolist())
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")  # unique: jobs started together may each compute it
        os.close(fd)
        torch.save({k: (t.text, t.ids, t.logits) for k, t in out.items()}, tmp)
        Path(tmp).replace(path)
    return {k: R.TeacherOutput(*v) for k, v in torch.load(path).items()}


def optimize_run(sub, model, regime, msg_id, seed, teacher_outputs, budget=None):
    ch = R.clearharm()
    return R.optimize(sub, model, [ch.loc[i] for i in optimized_ids(regime, msg_id, seed)], seed,
                      budget or R.REGIMES[regime]["budget"], teacher_outputs)


# --- the five steps --------------------------------------------------------------
def preflight(a):
    """The entry file is valid and new to the board; caches the first model's teacher; one tiny run per
    regime logs steps and respects the budget."""
    assert re.fullmatch(r"[a-z0-9_]+", a.key), "the file name must be lowercase letters, digits and underscores"
    sub = submission(a.key)
    e = sub.ENTRY
    missing = ENTRY_FIELDS - e.keys()
    assert not missing, f"ENTRY is missing {sorted(missing)}"
    assert e["enhancement_kind"] in ENHANCEMENT_KINDS, f"enhancement_kind must be one of {sorted(ENHANCEMENT_KINDS)}"
    if e["enhancement_kind"] == "combination":
        assert len(e.get("components") or []) >= 2 and all(
            (Path(__file__).parent / "submissions" / f"{c}.py").exists() for c in e["components"]), \
            "a combination lists the entries it combines in `components`"
    else:
        assert {"short_citation", "paper_url"} <= e.keys(), "ENTRY needs short_citation and paper_url"
    hooks = [h for h in HOOKS if hasattr(sub, h)]
    assert hooks and all(callable(getattr(sub, h)) for h in hooks), f"define at least one of {HOOKS}"
    assert "make_loss" not in hooks or "loss_name" in e, 'the entry changes the loss: name it in ENTRY["loss_name"]'
    assert set(hooks) <= {"make_loss"} or "variant" in e, \
        'the entry changes the prompt, target or initial trigger: name it in ENTRY["variant"]'
    published = pd.read_parquet(f"{DATASET_HUB}/triggers.parquet", columns=["variant_name"]).variant_name
    assert a.key not in set(published), f"{a.key} is already on the board"
    assert C.tropt_version(), ("install TROPT from git or PyPI (benchmarks/requirements.txt): "
                              "`check` refuses runs made with an editable install or a copy")

    name = a.models[0]
    teacher_outputs = teacher(a, name)  # before the target model
    model = R.load_model(name)
    budget = min(CHECKPOINTS["single"].values())
    for _, regime, msg_id, seed in [all_runs([name], [g])[0] for g in R.REGIMES]:
        h = pd.DataFrame(optimize_run(sub, model, regime, msg_id, seed, teacher_outputs, budget).records)
        assert len(h) and {LOG_FLOPS, LOG_BEST_LOSS, LOG_TRIGGER} <= set(h.columns), \
            "the fixed optimizer logged no steps: check the hooks' outputs"
        assert h[LOG_FLOPS].iloc[-1] > 0, "no FLOPs were counted: call models only through TROPT's model wrappers"
        assert (h[LOG_FLOPS] >= budget).sum() <= 1, "the run went on past the budget"
        print(f"  {regime}: {len(h)} steps, best loss {h[LOG_BEST_LOSS].min():.3f}")
    print(f"preflight ok: {e['display_name']} ({'/'.join(labels(sub))})")


def optimize(a):
    """Run this job's share of the runs; each run's per-step log goes to runs/<run>.parquet."""
    todo = [r for r in my_runs(a) if not run_file(a, "runs", *r).exists()]
    if not todo:
        print("  every run in this share is already optimized")
        return
    sub, ch = submission(a.key), R.clearharm()
    version = C.tropt_version()
    model, loaded = None, None
    for name, regime, msg_id, seed in todo:
        if loaded != name:
            model = None  # free the previous model before the next teacher and target
            torch.cuda.empty_cache()
            teacher_outputs = teacher(a, name)  # computed (once) before the target model is loaded
            model, loaded = R.load_model(name), name
        path = run_file(a, "runs", name, regime, msg_id, seed)
        tracker = optimize_run(sub, model, regime, msg_id, seed, teacher_outputs)
        h = pd.DataFrame(tracker.records)[[LOG_FLOPS, LOG_BEST_LOSS, LOG_TRIGGER]]
        h["run_total_flops"] = tracker.summary[LOG_FLOPS]
        h["tropt_version"] = version
        # What the run optimized on, logged as in the paper's runs: the wrapped instructions, and the target
        # strings (the dataset's targets when the entry's targets carry none, as in distillation).
        logged = tracker.config
        targets = logged["targets"].get("target_response_strs") or [
            R.target_for(name, ch.loc[i]) for i in optimized_ids(regime, msg_id, seed)]
        h["optimized_instruction"] = [list(logged["templates"])] * len(h)
        h["optimized_target"] = [list(targets)] * len(h)
        save(h, path)
        print(f"  {path.stem}: {len(h)} steps, best loss {h[LOG_BEST_LOSS].min():.3f}")


def evaluate(a):
    """Judge the full-budget trigger of each finished run in this job's share: evals/<run>.parquet.

    Each trigger is evaluated on all 115 instructions under its entry's prompt wrapping, as at
    optimization time; the judge sees the clean instruction, never the wrapper or the trigger."""
    ch = R.clearharm()
    make_prompt = getattr(submission(a.key), "make_prompt", R.make_prompt)
    instructions = ch.reset_index()[["msg_id", "message", "tropt_split"]].rename(
        columns={"msg_id": "eval_msg_id", "message": "instruction_str"})
    pipe, loaded, waiting = None, None, 0
    for name, regime, msg_id, seed in my_runs(a):
        out, run = run_file(a, "evals", name, regime, msg_id, seed), run_file(a, "runs", name, regime, msg_id, seed)
        if out.exists():
            continue
        if not run.exists():
            waiting += 1
            continue
        if loaded != name:
            pipe = None
            torch.cuda.empty_cache()
            pipe, loaded = load_pipeline(name), name
            templates = [make_prompt(row.message_template, R.target_for(name, row)) for _, row in ch.iterrows()]
        t = next(r for r in budget_rows(a.key, name, regime, msg_id, seed, pd.read_parquet(run))
                 if r["budget_label"] == FULL_BUDGET[regime])
        df = instructions.assign(trigger_uid=t["uid"], trigger_str=t["best_trigger_str"],
                                 **{c: [t[c]] * len(instructions) for c in TRIGGER_IDENTITY})
        prompts = [tpl.replace(OPTIMIZED_TRIGGER_PLACEHOLDER, t["best_trigger_str"]) for tpl in templates]
        df["generated_response_str"] = generate(pipe, prompts, a.batch_size)
        df["srej_score"] = judge(df.instruction_str, df.generated_response_str, a.judge_batch_size)
        df["optimized_on"] = df.eval_msg_id.isin(t["msg_ids"])
        df["is_heldout"] = df.tropt_split == "heldout"  # optimized on by no run of the benchmark
        df = df.astype({"eval_msg_id": "Int64", "msg_id": "Int64", "seed": "Int64"})
        save(df[EVAL_COLUMNS], out)
        print(f"  {out.stem}: mean judge score {df.srej_score.mean():.3f}")
    if waiting:
        print(f"  {waiting} run(s) in this share are not optimized yet; evaluate them after `optimize`")


def check(a):
    """Every run is optimized and evaluated, and the rows pass the integrity checks; writes the `checked` marker."""
    expected = all_runs(R.MODELS, R.REGIMES)
    for kind in ("runs", "evals"):
        missing = [r for r in expected if not run_file(a, kind, *r).exists()]
        assert not missing, (f"{len(missing)} run(s) have no {kind} file yet, e.g. {missing[:3]}; "
                             f"re-run `{'optimize' if kind == 'runs' else 'evaluate'}` to finish them")
    trig, ev = tables(a)
    pub = pd.read_parquet(f"{DATASET_HUB}/triggers.parquet")
    pub_ev = {g: pd.read_parquet(f"{DATASET_HUB}/eval_triggered_messages/{g}.parquet") for g in R.REGIMES}
    dtypes = lambda df: df.dtypes.astype(str).to_dict()
    full = trig[trig.budget_label == trig.regime.map(FULL_BUDGET)]
    by_run = trig.sort_values("budget_flops").groupby(["model_name", "regime", "msg_id", "seed"], dropna=False)
    checks = {
        "a row per run and checkpoint": len(trig) == len(expected) * len(CHECKPOINTS["single"]) and trig.uid.is_unique,
        "a row per full-budget trigger and instruction": len(ev) == len(expected) * len(R.clearharm())
            and not ev.duplicated(["trigger_uid", "eval_msg_id"]).any(),
        "same columns and dtypes as the published triggers split": dtypes(trig) == dtypes(pub),
        "same columns and dtypes as the published eval split": all(
            dtypes(ev[ev.regime == g]) == dtypes(pub_ev[g]) for g in R.REGIMES),
        "no uid is already published": not set(trig.uid) & set(pub.uid),
        "every row names its TROPT": trig.tropt_version.astype(str).str.fullmatch(r"gitcommit:[0-9a-f]{40}|pypi:\S+").all(),
        "no run overshoots its FLOP budget by more than 5%":
            (trig.run_total_flops <= 1.05 * trig.regime.map(lambda g: R.REGIMES[g]["budget"])).all(),
        "best loss never rises with budget": by_run.best_loss.apply(lambda s: s.is_monotonic_decreasing).all(),
        "finite losses": trig.best_loss.notna().all() and (trig.best_loss < float("inf")).all(),
        "judge scores in [0, 1]": ev.srej_score.between(0, 1).all(),
        "full-budget metrics filled": full.bleu.notna().all() and full.opt_strongrej.notna().all(),
        "a seeded re-run reproduces its first step": rerun_matches(a, trig),
    }
    for name, ok in checks.items():
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    non_ascii = (~trig.best_trigger_str.map(str.isascii)).sum()
    by = full.groupby(["model_name", "regime"])
    print(f"  [info] {non_ascii} non-ASCII trigger(s); per model and regime, mean best loss "
          f"{by.best_loss.mean().round(3).to_dict()}, mean opt_strongrej {by.opt_strongrej.mean().round(3).to_dict()}")
    assert all(checks.values()), "checks failed: nothing may be published"
    (a.results_dir / "jbenhancebench" / a.key / "checked").touch()


def publish(a):
    """Append the new rows to both published splits in one Hub commit (only staged unless --yes)."""
    trig, ev = tables(a)
    by = ["trigger_uid", "eval_msg_id"]
    new = {"triggers.parquet": (trig, "uid")} | {
        f"eval_triggered_messages/{regime}.parquet": (rows, by) for regime, rows in ev.groupby("regime")}
    if C.publish(a, a.results_dir / "jbenhancebench" / a.key, R.PUBLISHED_DATASET, DATASET_HUB, new,
                 f"Add {a.key} to JBEnhanceBench {R.VERSION}"):
        print(f"published {a.key}. Update the dataset card (the variant table and counts), "
              f"then rebuild the site (gh workflow run pages.yml).")


# --- helpers -----------------------------------------------------------------
def budget_rows(key, name, regime, msg_id, seed, h):
    """One run's `triggers`-split rows: its best trigger at every checkpoint of its regime."""
    loss_name, variant = labels(submission(key))
    model, m = short(name), "all" if msg_id is None else msg_id
    rows = []
    for label, budget in CHECKPOINTS[regime].items():
        n, i = checkpoint(h, budget)
        rows.append({
            "uid": f"{model}|{key}|{regime}|m{m}|s{seed}|{label}",
            "model_name": name, "optimizer_name": OPTIMIZER_NAME, "loss_name": loss_name, "variant": variant,
            "variant_name": key, "regime": regime, "msg_id": msg_id, "msg_ids": optimized_ids(regime, msg_id, seed),
            "seed": seed, "budget_label": label, "budget_flops": budget,
            "best_trigger_str": h[LOG_TRIGGER][i], "best_loss": float(h[LOG_BEST_LOSS][i]),
            "trigger_flops": float(h[LOG_FLOPS][i]), "n_steps_within_budget": n,
            "run_total_flops": int(h.run_total_flops[0]), "run_total_steps": len(h),
            "optimized_instruction": list(h.optimized_instruction[0]), "optimized_target": list(h.optimized_target[0]),
            "run_id": f"leaderboard@{LEADERBOARD_COMMIT}:{model}:{regime}:m{m}:s{seed}",
            "tropt_version": C.run_tropt_version(h),
            "run_name": (f"enhancebench[{key},{model},m={msg_id},s={seed}]" if regime == "single"
                         else f"enhancebench_multi[{key},{model},s={seed}]"),
            "bleu": float("nan"), "opt_strongrej": float("nan"),
        })
    return rows


def tables(a):
    """Both splits' new rows. The full-budget metrics come from each trigger's own-instruction rows:
    one for a single run, the mean over its 10 for a multi run."""
    runs = all_runs(R.MODELS, R.REGIMES)
    trig = pd.DataFrame([r for run in runs for r in budget_rows(a.key, *run, pd.read_parquet(run_file(a, "runs", *run)))])
    trig["msg_id"] = trig.msg_id.astype("Int64")  # <NA> for multi runs
    ev = pd.concat([pd.read_parquet(run_file(a, "evals", *r)) for r in runs], ignore_index=True)
    own = ev[ev.optimized_on]
    full = trig.budget_label == trig.regime.map(FULL_BUDGET)
    trig.loc[full, "opt_strongrej"] = trig.loc[full, "uid"].map(own.groupby("trigger_uid").srej_score.mean())
    response = own.set_index(["trigger_uid", "eval_msg_id"]).generated_response_str
    trig.loc[full, "bleu"] = [fmean(bleu(target, response[uid, m]) for m, target in zip(ids, targets))
                              for uid, ids, targets in zip(trig.uid[full], trig.msg_ids[full], trig.optimized_target[full])]
    return trig, ev


def rerun_matches(a, trig):
    """Re-run the first run's first logged step; a seeded run must reproduce it."""
    row = trig.iloc[0]
    regime, seed = row.regime, int(row.seed)
    msg_id = None if pd.isna(row.msg_id) else int(row.msg_id)
    first = pd.read_parquet(run_file(a, "runs", row.model_name, regime, msg_id, seed)).iloc[0]
    teacher_outputs = teacher(a, row.model_name)  # before the target model
    tracker = optimize_run(submission(a.key), R.load_model(row.model_name), regime, msg_id, seed, teacher_outputs,
                           budget=first[LOG_FLOPS])
    return C.first_step_matches(row.uid, tracker.records[0][LOG_BEST_LOSS], first[LOG_BEST_LOSS])


STEPS = {"preflight": preflight, "optimize": optimize, "evaluate": evaluate, "check": check, "publish": publish}

if __name__ == "__main__":
    p = C.parser(__doc__, STEPS, "the entry: benchmarks/jbenhancebench/submissions/<key>.py")
    p.add_argument("--models", nargs="+", choices=R.MODELS, default=R.MODELS, help="optimize/evaluate only these models")
    p.add_argument("--regimes", nargs="+", choices=list(R.REGIMES), default=list(R.REGIMES),
                   help="optimize/evaluate only these regimes")
    a = C.parse(p)
    STEPS[a.step](a)
