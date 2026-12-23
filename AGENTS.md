# AGENTS.md

Leaderboards for TROPT's benchmarks. The usual task is adding a submission: one new file, nothing else.
[SUBMITTING.md](SUBMITTING.md) has the full rules and every `ENTRY` field.

## Add a submission

- **JBOptBench** (an optimizer): `benchmarks/jboptbench/submissions/<key>.py` with `ENTRY` and
  `make_optimizer(r)`. Start from the closest baseline in that folder.
- **JBEnhanceBench** (a change around the fixed MAC optimizer):
  `benchmarks/jbenhancebench/submissions/<key>.py` with `ENTRY` and any of `make_loss`, `make_prompt`,
  `make_targets`, `make_initial_trigger`. A combination imports its components' hooks and lists them
  in `components` (see `gcg_prs_jbtarget.py`).
- **EmbOptBench** (an optimizer, against embedding models): `benchmarks/emboptbench/submissions/<key>.py`,
  as for JBOptBench.
- `<key>`: lowercase letters, digits and underscores, not already on the board.
- JBEnhanceBench labels: `loss_name` if you define `make_loss`, `variant` if you define any other hook.
  A combination joins its components' labels with `+` (e.g. `jailbroken-target+begging-init`).
- `short_citation` and `paper_url` name the paper whose method the entry implements.
- Don't change the recipes (`benchmarks/*/recipe.py`), `benchmarks/common/` or other entries.
- Check the file: `python -m benchmarks.<benchmark>.submit preflight <key>` (GPU, plus Hugging Face access
  to the gated datasets; `pip install -r benchmarks/requirements.txt`).
- Open a PR with the one file.

## Run a merged submission (maintainers)

`python -m benchmarks.<benchmark>.submit {preflight,optimize,evaluate,check,publish} <key>`, in that order.
Split `optimize` and `evaluate` over jobs with `--shard i/n`; `publish` only stages until given `--yes`.
Install TROPT from `benchmarks/requirements.txt` (bump its pin if the optimizer was merged after it):
`check` refuses an editable install. `publish` needs a `check` newer than every result file, and takes
one entry at a time. See [SUBMITTING.md](SUBMITTING.md#maintainers-running-the-jboptbench-submitter).

## Layout

- `benchmarks/<benchmark>/`: `recipe.py` (fixed), `submissions/`, `submit.py`
- `benchmarks/common/`: what the benchmarks share
- `build.py`: datasets → `site/data/*.json` (`pip install -r requirements.txt`)
- `site/`: the static pages
