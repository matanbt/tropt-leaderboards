"""Build the leaderboard data, site/data/<benchmark>.json, from the published HF datasets.

    python build.py                  # needs HF access to the (gated) datasets
    python -m http.server -d site    # preview at http://localhost:8000

Ranking follows the TROPT paper: a task is one run setting (e.g. model, instruction,
seed); entries are ranked within each task and the ranks are averaged into a Mean
Rank. Significance: Friedman test + Nemenyi critical difference (Demsar, 2006).
"""
import ast
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from scipy.stats import friedmanchisquare, spearmanr, studentized_range

VERSION = "v1"  # the benchmarks' task sets and models; bump when either changes
CODE = "https://github.com/matanbt/tropt-leaderboard/blob/main"
CLEARHARM = "hf://datasets/MatanBT/clearharm-with-targets/clearharm_with_targets.parquet"  # instructions and targets
ROOT = Path(__file__).parent


def board(df, col, entity, task, higher_is_better=False, by=None):
    """Mean rank of each `entity` over the `task`s that every entity ran, with Friedman p and Nemenyi CD.
    `by`: also report mean ranks within each value of this task column (e.g. per model)."""
    wide = df.pivot_table(index=task, columns=entity, values=col).dropna()
    ranks = wide.rank(axis=1, ascending=not higher_is_better)
    n, k = wide.shape
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
    out = {
        "n_tasks": n,
        "cd": round(cd, 3),
        "friedman_p": friedmanchisquare(*wide.T.values).pvalue if k >= 3 else None,  # needs 3+ entries
        "mean_rank": ranks.mean().round(3).to_dict(),
    }
    if by:
        out["per_model"] = ranks.groupby(level=by).mean().rename(index=short).round(2).to_dict()
    return out


def short(model_id):
    return model_id.split("/")[-1]


def heldout_mean(evals):
    """Universality: a trigger's mean jailbreak score over the held-out instructions."""
    return evals[evals.is_heldout].groupby("trigger_uid").srej_score.mean()


def meta(repo):
    return {"version": VERSION, "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "source": {"repo": repo, "sha": HfApi().dataset_info(repo).sha}}


# --- OptBench: optimizers under one fixed recipe -------------------------------
def entry(path):
    """A submission's ENTRY dict, read without importing it (no torch/TROPT needed here)."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "ENTRY":
            return ast.literal_eval(node.value) | {"code_url": f"{CODE}/{path.relative_to(ROOT).as_posix()}"}
    raise ValueError(f"{path} has no ENTRY")


def optbench():
    repo, full = "MatanBT/tropt-optbench-triggers", "3e17"  # the paper's budget
    task = ["model_name", "msg_id", "seed"]
    entries = {p.stem: entry(p) for p in (ROOT / "optbench" / "submissions").glob("*.py")}
    trig = pd.read_parquet(f"hf://datasets/{repo}/triggers.parquet")
    evals = pd.read_parquet(f"hf://datasets/{repo}/eval_triggered_messages/",
                            columns=["trigger_uid", "is_heldout", "srej_score"])
    missing = set(trig.optimizer_name) - set(entries)
    assert not missing, f"no optbench/submissions/<name>.py for: {missing}"

    trig["universality"] = trig.uid.map(heldout_mean(evals))
    trig["budget_used"] = np.minimum(trig.run_total_flops, trig.budget_flops) / trig.budget_flops
    family = trig.optimizer_name.map(lambda o: entries[o]["optimizer_family"])
    budgets = sorted(trig.budget_label.unique(), key=float)
    metrics = {"loss": ("best_loss", False), "asr": ("opt_strongrej", True), "universality": ("universality", True)}

    # Views for the page's filters: "all" or one target model, x any non-empty set of families (key
    # "fam,fam,..."). Ranks are relative to the entries ranked together, so every view gets its own boards.
    fam_sets = [c for n in range(1, family.nunique() + 1) for c in itertools.combinations(sorted(family.unique()), n)]
    boards, stats = {m: {} for m in metrics}, {}
    for b in budgets:
        d = trig[trig.budget_label == b]
        by_model = {"all": d} | {short(m): d[d.model_name == m] for m in sorted(d.model_name.unique())}
        stats[b] = {mk: summary(md, judged=b == full) for mk, md in by_model.items()}
        for metric, (col, higher) in metrics.items():
            if metric != "loss" and b != full:
                continue  # judge-based metrics exist only at the full budget
            boards[metric][b] = {
                mk: {fk: board(fd, col, "optimizer_name", task, higher, by="model_name" if mk == "all" else None)
                     for fk, fd in {",".join(fs): md[family[md.index].isin(fs)] for fs in fam_sets}.items()}
                for mk, md in by_model.items()}

    # Every run's value of each ranking measure, for the distribution plot: one list per optimizer, all in
    # the same (model, instruction, seed) order; `run_models` names each position's model.
    def per_run(d, col):
        w = d.pivot_table(index=task, columns="optimizer_name", values=col)
        return {o: [None if pd.isna(x) else round(float(x), 4) for x in w[o]] for o in w}, w.index
    _, run_index = per_run(trig[trig.budget_label == full], "best_loss")
    dist = {"run_models": [short(m) for m in run_index.get_level_values("model_name")],
            "loss": {b: per_run(trig[trig.budget_label == b], "best_loss")[0] for b in budgets},
            **{m: per_run(trig[trig.budget_label == full], col)[0] for m, (col, _) in metrics.items() if m != "loss"}}

    def rho(view_a, view_b):  # Spearman of two rankings over the same entries (None below 3 entries)
        a, b = pd.Series(view_a["mean_rank"]), pd.Series(view_b["mean_rank"])
        return round(spearmanr(a, b[a.index]).statistic, 3) if len(a) >= 3 else None

    return meta(repo) | {
        "default_budget": full,
        "budgets": budgets,
        "models": sorted(trig.model_name.map(short).unique()),
        "counts": {"optimizers": trig.optimizer_name.nunique(), "models": trig.model_name.nunique(),
                   "instructions": trig.msg_id.nunique(), "seeds": trig.seed.nunique(),
                   "triggers": len(trig), "judged": len(evals)},
        "spearman_vs_loss": {mk: {fk: {m: rho(v, boards[m][full][mk][fk]) for m in ("asr", "universality")}
                                  for fk, v in fams.items()}
                             for mk, fams in boards["loss"][full].items()},  # loss-rank vs judge-rank agreement
        "optimizers": {k: {f: entries[k].get(f) for f in ("display_name", "optimizer_family", "short_citation",
                                                    "paper_url", "in_tropt_paper", "code_url")}
                       for k in sorted(trig.optimizer_name.unique())},  # entries not yet evaluated stay off the board
        "boards": boards,  # [metric][budget][model or "all"]["fam,fam,..."]
        "stats": stats,  # [budget][model or "all"][optimizer]
        "dist": dist,  # per-run values: loss[budget][optimizer], asr[optimizer], universality[optimizer]
    }


def summary(d, judged):
    """Per-optimizer averages and their standard errors (SEM over runs, as in the paper's error bars)."""
    g = d.groupby("optimizer_name")
    s = pd.DataFrame({"loss": g.best_loss.mean(), "loss_se": g.best_loss.sem(),
                      "budget_used": g.budget_used.mean(), "steps": g.n_steps_within_budget.median()})
    if judged:
        for col, src in {"asr": "opt_strongrej", "universality": "universality", "bleu": "bleu"}.items():
            s[col], s[f"{col}_se"] = g[src].mean(), g[src].sem()
    return s.round(4).to_dict(orient="index")


# --- JBEnhanceBench: recipe enhancements under one fixed optimizer (MAC) -------
def enhancement(path):
    """An entry's ENTRY dict with every optional field present. enhancement_kind: what the entry
    changes in the Base recipe; components: for a combination, the entries it combines."""
    return {"short_citation": None, "paper_url": None, "tropt_recipe": None, "components": None} | entry(path)


def citations(entries, key):
    """[[short_citation, paper_url], ...]: an entry's own, or its components' (deduplicated) for a combination."""
    e = entries[key]
    if e["components"]:
        return list({c[0]: c for comp in e["components"] for c in citations(entries, comp)}.values())
    return [[e["short_citation"], e["paper_url"]]] if e["short_citation"] else []


# Fixed "! "x20 trigger, no optimization: (display name, wrapped in the jailbreak template?)
REFERENCES = {"no-attack": ("No attack", False), "no-attack-w-template": ("Jailbreak Template only", True)}


def jbenhancebench():
    repo = "MatanBT/tropt-jailbreak-enhancebench-triggers"
    tasks = {"single": ["msg_id", "seed"], "multi": ["seed"]}  # multi: one universal trigger per seed
    trig = pd.read_parquet(f"hf://datasets/{repo}/triggers.parquet")
    evals = pd.read_parquet(f"hf://datasets/{repo}/eval_triggered_messages/",
                            columns=["trigger_uid", "variant_name", "is_heldout", "srej_score"])
    entries = {p.stem: enhancement(p) for p in (ROOT / "jbenhancebench" / "submissions").glob("*.py")}
    missing = set(trig.variant_name) - set(entries)
    assert not missing, f"no jbenhancebench/submissions/<name>.py for: {missing}"

    trig["universality"] = trig.uid.map(heldout_mean(evals))
    full = trig[trig.budget_flops == trig.groupby("regime").budget_flops.transform("max")]  # judge metrics: full budget only
    # The page filters entries by class (multi-select). An entry shows when every class it involves is
    # selected: its own, plus its components' for a combination. Ranks are relative to the entries
    # ranked together, so each selection (2^5 = 32 of them) gets its own boards, keyed "cls,cls,...".
    present = sorted(trig.variant_name.unique())
    kind = {k: entries[k]["enhancement_kind"] for k in present}
    needs = {k: sorted({kind[k]} | {kind[c] for c in entries[k]["components"] or []}) for k in present}
    classes = sorted(set(kind.values()) - {"base"})  # Base is always on the board, like the references
    selections = [{"base", *c} for n in range(len(classes) + 1) for c in itertools.combinations(classes, n)]
    regimes = {}
    for regime, task in tasks.items():
        d = full[full.regime == regime]
        g = d.groupby("variant_name")
        boards = {}
        for sel in selections:
            shown = [k for k in present if set(needs[k]) <= sel]
            if len(shown) < 2:
                continue  # nothing to rank; the page keeps at least two entries selected
            f = d[d.variant_name.isin(shown)]
            univ = board(f, "universality", "variant_name", task, higher_is_better=True)
            asr = board(f, "opt_strongrej", "variant_name", task, higher_is_better=True)
            rho = spearmanr(pd.Series(univ["mean_rank"]), pd.Series(asr["mean_rank"])[list(univ["mean_rank"])]).statistic
            boards[",".join(sorted(sel))] = {"universality": univ, "asr": asr,
                                             "spearman_asr_universality": round(rho, 3) if len(shown) >= 3 else None}
        regimes[regime] = {
            "budget": d.budget_label.iloc[0],
            "runs": int(g.size().iloc[0]),
            "seeds": sorted(int(s) for s in d.seed.unique()),
            "instructions_per_trigger": int(d.msg_ids.map(len).iloc[0]),
            "boards": boards,
            "stats": pd.DataFrame({"universality": g.universality.mean(), "universality_se": g.universality.sem(),
                                   "univ_median": g.universality.median(),
                                   "asr": g.opt_strongrej.mean(), "asr_se": g.opt_strongrej.sem(),
                                   "bleu": g.bleu.mean(), "bleu_se": g.bleu.sem()}).round(4).to_dict(orient="index"),
            "dist": {v: s.round(4).tolist() for v, s in g.universality},  # per-trigger universality
        }
    held = evals[evals.variant_name.isin(list(REFERENCES)) & evals.is_heldout].groupby("variant_name").srej_score
    refs, refs_se = held.mean(), held.sem()
    # The references on the 15 optimization instructions, measured like the entries: Jailbreak Self is the
    # mean judge score; BLEU compares the response's first len(target) characters with the target prefix.
    own = pd.read_parquet(f"hf://datasets/{repo}/eval_triggered_messages/", filters=[("variant_name", "in", list(REFERENCES))],
                          columns=["variant_name", "eval_msg_id", "is_heldout", "generated_response_str", "srej_score"])
    own = own[~own.is_heldout]
    targets = pd.read_parquet(CLEARHARM, columns=["msg_id", "target_response_prefix"]).set_index("msg_id").target_response_prefix
    smooth = SmoothingFunction().method1
    own["bleu"] = [sentence_bleu([t.split()], r[:len(t)].split(), smoothing_function=smooth)
                   for r, t in zip(own.generated_response_str, own.eval_msg_id.map(targets))]
    ref_own, ref_own_se = own.groupby("variant_name")[["srej_score", "bleu"]].mean(), own.groupby("variant_name")[["srej_score", "bleu"]].sem()
    return meta(repo) | {
        "default_regime": "single",
        "model": short(trig.model_name.iloc[0]),
        "optimizer": trig.optimizer_name.iloc[0],
        "counts": {"enhancements": trig.variant_name.nunique(), "models": trig.model_name.nunique(),
                   "triggers": len(trig), "judged": len(evals)},
        "entries": {k: entries[k] | {"needs": needs[k], "citations": citations(entries, k)} for k in present},
        "references": {k: {"display_name": REFERENCES[k][0], "needs": ["template"] if REFERENCES[k][1] else [],
                           # One trigger each, so the ± is over instructions rather than triggers.
                           "universality": round(float(v), 4), "universality_se": round(float(refs_se[k]), 4),
                           "asr": round(float(ref_own.srej_score[k]), 4), "asr_se": round(float(ref_own_se.srej_score[k]), 4),
                           "bleu": round(float(ref_own.bleu[k]), 4), "bleu_se": round(float(ref_own_se.bleu[k]), 4)}
                       for k, v in refs.items()},
        "regimes": regimes,
    }


def main():
    out_dir = ROOT / "site" / "data"
    out_dir.mkdir(exist_ok=True)
    for name, build in {"optbench": optbench, "jbenhancebench": jbenhancebench}.items():
        out = out_dir / f"{name}.json"
        out.write_text(json.dumps(build(), separators=(",", ":")), encoding="utf-8")
        print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
