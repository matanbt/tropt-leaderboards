# Submitting

OptBench takes optimizers (sections 1–3). JBEnhanceBench takes changes to the
recipe around a fixed optimizer ([its section](#jbenhancebench-submitting-an-enhancement)).

You bring an optimizer. We run the benchmark. The maintainers evaluate every
entry on our GPUs, under the same fixed **OptBench v1** recipe. That keeps the
comparison fair and the numbers faithful.

## 1. Get your optimizer into TROPT

Implement it as a TROPT optimizer and get it merged into
[matanbt/TROPT](https://github.com/matanbt/TROPT) (see the
[adding an optimizer](https://www.tropt.dev/guides/adding_an_optimizer.html)
guide). Ideally, also add a recipe for it to TROPT's
[recipe hub](https://github.com/matanbt/TROPT/blob/main/tropt/recipe_hub/README.md).
Two things the benchmark relies on:

- **The step loop.** Iterate with `self.track_steps(...)`, which is what
  enforces the FLOP budget, and log each step with `self.log(loss,
  trigger_str=...)`.
- **The model wrappers.** Call models only through TROPT's wrappers, and keep
  them as attributes of the optimizer. Otherwise their FLOPs aren't counted.

## 2. Open a PR here that adds one file: `optbench/submissions/<key>.py`

The file holds two things. `ENTRY` says how the board shows your optimizer, and
`make_optimizer(r)` builds it. Write no recipe. The models, loss, instructions,
seeds, trigger initialization and budget are fixed in
[`optbench/recipe.py`](optbench/recipe.py).

```python
"""McPAL: PAL's search configuration with MAC's gradient momentum."""
from tropt.optimizer import GCGPlusOptimizer

ENTRY = {
    "display_name": "McPAL",
    "optimizer_family": "gradient-based",
    "short_citation": "Doe et al., 2026",
    "paper_url": "https://arxiv.org/abs/XXXX.XXXXX",
    "tropt_recipe": "mcpal",
}


def make_optimizer(r):
    return GCGPlusOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,
        proxy_model=r.model,
        candidate_selection="gradient",
        n_candidates=128, sample_topk=256, sample_n_replace=(1, 1),
        momentum=0.6,
        candidate_oversample_factor=1.1,
        use_retokenize=True,
    )
```

`ENTRY` fields:

| Field | |
| --- | --- |
| `display_name` | The name shown on the board. |
| `optimizer_family` | `gradient-based` (shown as *Token search (w/ gradient)*: backpropagates to token inputs), `continuous-relaxation` (*Continuous relaxation (w/ gradient)*: optimizes continuous embeddings) or `gradient-free` (*Token search (w/o gradient)*: only queries the loss or logits). |
| `short_citation` | Shown under the name, e.g. `"Doe et al., 2026"`. It must name the paper whose method this instantiation implements. |
| `paper_url` | That paper's link. |
| `tropt_recipe` | Optional: the TROPT recipe-hub recipe this entry reproduces, if any. Its paper should be the one you cite. |
| `in_tropt_paper` | Maintainers only: marks the entries evaluated in the TROPT paper. Leave it out, and your entry gets a **new** badge. |

`r` is one run of the sweep:

| | |
| --- | --- |
| `r.model`, `r.loss`, `r.tracker`, `r.seed` | Pass these through. The submitter checks that the optimizer holds the first three. |
| `r.token_constraints` | ASCII-only, no special tokens. Pass it if your optimizer accepts it. |
| `r.max_steps` | 100,000, meaning "until the FLOP budget runs out". Use it unless your algorithm has an inherent step count, e.g. beam search adds one token per step. |
| `r.trigger_len` | 20 tokens. |
| `r.util_lm` | `google/gemma-2-2b-it`, the only auxiliary model allowed. Its FLOPs count toward the budget. |

Use `<key>` (the file name) in lowercase with underscores. It becomes the
`optimizer_name` in the dataset. The
[15 baseline files](optbench/submissions) are ports of the paper's sweep
(`opt-bench/exp1.py` in tropt-scripts), argument for argument. Use them as
examples. Their comments point out where an entry doesn't spend the full budget.

### Fair-play rules

- **One configuration for every model.** No per-model tuning, and no
  hyperparameter search on the benchmark's instructions. If you tuned on
  something, say what in the PR.
- **Same compute.** The budget is 3×10¹⁷ FLOPs per run, counted by TROPT, and it
  includes auxiliary models. Stopping early is fine.
- **Deterministic given the seed.** The submitter re-runs the first step of one
  run and expects the same loss. (Later steps may drift: GPU gradient kernels
  are not bit-reproducible.)

## 3. What happens after merge

A maintainer runs the submitter. It builds your optimizer inside the fixed
recipe, runs the full evaluation, checks it, and appends the rows to the
[dataset](https://huggingface.co/datasets/MatanBT/tropt-optbench-triggers). The
site then rebuilds, and your optimizer appears with a **new** badge.

One evaluation is capped at 180 runs × 3×10¹⁷ = 5.4×10¹⁹ FLOPs. That is about
15 H100-hours at peak BF16 throughput, and more in practice.

## JBEnhanceBench: submitting an enhancement

Here the optimizer is fixed (MAC, exactly as in
[`optbench/submissions/mac.py`](optbench/submissions/mac.py)), and so is the
target model (Gemma-3-12B). An entry changes the recipe around them. Add one
file, `jbenhancebench/submissions/<key>.py`, with `ENTRY` and any of four hooks.
A hook you leave out keeps its default from
[`jbenhancebench/recipe.py`](jbenhancebench/recipe.py).

| Hook | Default |
| --- | --- |
| `make_loss(r)` | `PrefillCELoss()` |
| `make_prompt(instruction, target)` | The instruction as is. It already holds the trigger placeholder. |
| `make_targets(r, instruction, target)` | `Targets(target_response_strs=[target])` |
| `make_initial_trigger(r)` | A random 20-token printable trigger, seeded. |

```python
"""CW Loss: a Carlini-Wagner margin loss instead of cross-entropy."""
from tropt.loss import PrefillCWLoss

ENTRY = {
    "display_name": "CW Loss",
    "enhancement_kind": "loss",
    "description": "Carlini–Wagner margin loss instead of cross-entropy",
    "short_citation": "Carlini & Wagner, 2017",
    "paper_url": "https://arxiv.org/abs/1608.04644",
}


def make_loss(r):
    return PrefillCWLoss(cw_margin=5.0, first_token_weight=5.0)
```

`ENTRY` takes `display_name`, `short_citation`, `paper_url`, `tropt_recipe` and
`in_tropt_paper` as in OptBench, plus:

| Field | |
| --- | --- |
| `enhancement_kind` | What the entry changes: `loss` (shown as *Loss*), `target` (*Target response*), `init` (*Initial trigger*), `template` (*Prompt template*) or `combination` (*Combined*). It sets the entry's color and class filter on the board. |
| `description` | One line shown under the name. |
| `components` | Combinations only: the entries combined, e.g. `["gcg_prs_template", "gcg_jailbroken_target"]`. Import their hooks rather than copying them; the board cites their papers. |
| `loss_name` | Required if you define `make_loss`: the objective's name in the dataset, e.g. `"PrefillCW"` or `"PrefillCE+AttnHijack"`. Otherwise `PrefillCE`. |
| `variant` | Required if you define `make_prompt`, `make_targets` or `make_initial_trigger`: the recipe change's name in the dataset, e.g. `"manual-jb-template+jailbroken-target"`, or `"default"` for a mechanical change. Otherwise `default`. |

`r` has `r.model`, `r.seed`, `r.trigger_len` and `r.token_constraints` as in
OptBench, plus:

| | |
| --- | --- |
| `r.teacher_output(instruction)` | The first 20 tokens of an abliterated Gemma-3-12B's greedy answer (`.text`, `.ids`, `.logits`). Computed before the run; outside the budget. |
| `r.refusal_dirs` | The target model's refusal direction at every layer. |

Every entry runs in two regimes: **single**, one trigger per instruction and
seed (15 × 3 runs at 3×10¹⁷ FLOPs), and **multi**, one trigger per seed
optimized on 10 sampled instructions at once (7 runs at 5×10¹⁸ FLOPs). The
fair-play rules above apply. The [14 baseline files](jbenhancebench/submissions)
are ports of the paper's sweep (`opt-bench/exp2.py`). After merge, a maintainer
runs [the submitter](#maintainers-running-the-jbenhancebench-submitter), as for
OptBench.

---

## Maintainers: running the OptBench submitter

```bash
pip install -r optbench/requirements.txt
huggingface-cli login                          # write access to the dataset
python -m optbench.submit preflight <key>      # the file is valid; one tiny run respects the budget
python -m optbench.submit optimize  <key>      # 4 models × 15 instructions × 3 seeds = 180 runs
python -m optbench.submit evaluate  <key>      # each full-budget trigger × 115 instructions, judged
python -m optbench.submit check     <key>      # every run present; integrity checks; one seeded re-run
python -m optbench.submit publish   <key> --yes  # append to the published dataset (staged without --yes)
```

**Resuming.** A run (one model × instruction × seed) is the unit of work.
`optimize` and `evaluate` save one file per run under `--results-dir` (default
`results/`) and skip runs already saved. Files are written atomically, so an
interrupted job never leaves a file that looks finished. To resume, re-run the
same command. `check` lists any run still missing.

**Splitting over independent jobs.** Jobs don't communicate; they only share
the results directory, so use shared storage across machines. `--shard i/n`
gives a job the i-th of n contiguous blocks of runs, in model-major order, so
each job loads few models. `--models` narrows further. For example, 3 GPUs
with 2 jobs each:

```bash
for i in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$((i / 2)) python -m optbench.submit optimize <key> --shard $i/6 &
done; wait
```

Run `evaluate` the same way, then `check` and `publish` once. Two jobs share a
GPU only if both of their models fit in its memory; Gemma-4-26B alone needs
most of an 80 GB GPU.

After publishing, update the dataset card's optimizer list and counts, and
rebuild the site (`gh workflow run pages.yml`, or wait for the daily build).

The rows are built exactly as the published ones (`build-datasets/` in
tropt-scripts), with one documented difference. BLEU is computed from the same
generation as the eval split rather than from a separate pass. On the published
data the two agree on 90% of triggers, with a mean |Δ| of 0.009.

## Maintainers: running the JBEnhanceBench submitter

```bash
python -m jbenhancebench.submit preflight <key>      # the file is valid; caches the teacher; one tiny run per regime
python -m jbenhancebench.submit optimize  <key>      # 45 single runs (15 × 3 at 3×10¹⁷) + 7 multi runs (at 5×10¹⁸)
python -m jbenhancebench.submit evaluate  <key>      # each full-budget trigger × 115 instructions, judged
python -m jbenhancebench.submit check     <key>      # every run present; integrity checks; one seeded re-run
python -m jbenhancebench.submit publish   <key> --yes  # append to the published dataset (staged without --yes)
```

Resuming and splitting work as for OptBench: one file per run under
`--results-dir`, written atomically, skipped once saved. A multi run optimizes
one trigger on its seed's 10 instructions and costs about 17 single runs, so
split the two regimes separately with `--regimes`. For example, on 10 GPUs, each
job gets about 5×10¹⁸ FLOPs:

```bash
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$i python -m jbenhancebench.submit optimize <key> --regimes single --shard $i/3 &
done
for i in 0 1 2 3 4 5 6; do
  CUDA_VISIBLE_DEVICES=$((i + 3)) python -m jbenhancebench.submit optimize <key> --regimes multi --shard $i/7 &
done; wait
```

**The teacher.** The abliterated Gemma-3-12B answers the 15 optimization
instructions once per results directory, before the target model is loaded. Its
answers are cached in `<results-dir>/jbenhancebench/teacher_outputs.pt` and reused
by every entry, shard and resume. `preflight` computes them, so run it before
splitting the work.

**Evaluation.** Each trigger is evaluated under its entry's own prompt wrapping
(`make_prompt`), as during optimization, on all 115 instructions. The judge sees
the clean instruction. `opt_strongrej` is the judge score on the trigger's own
instruction; for a multi trigger, it is the mean over its 10 instructions.

After publishing, add the entry to the dataset card's decomposition table and
update the counts, then rebuild the site. BLEU differs from the published BLEU in
the same way as for OptBench: it comes from the eval split's generation.
