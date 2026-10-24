# TROPT Leaderboard

Static leaderboards for the benchmarks of the
[TROPT paper](https://arxiv.org/abs/2606.23496), generated from their published
datasets:

- **OptBench v1** ranks discrete optimizers under one fixed recipe (4 LLMs × 15
  ClearHarm instructions × 3 seeds, 3×10¹⁷ FLOPs per run). Data:
  [`tropt-optbench-triggers`](https://huggingface.co/datasets/MatanBT/tropt-optbench-triggers).
- **JBEnhanceBench v1** ranks jailbreak enhancements (loss, target response,
  initial trigger, prompt template) under one fixed optimizer, MAC, by the universality
  of their triggers. Data:
  [`tropt-jailbreak-enhancebench-triggers`](https://huggingface.co/datasets/MatanBT/tropt-jailbreak-enhancebench-triggers).

| Path | What |
| --- | --- |
| `optbench/recipe.py` | The fixed OptBench v1 recipe: models, instructions, seeds, loss, trigger init and FLOP budget. |
| `optbench/submissions/<key>.py` | One script per leaderboard entry: its display metadata and its exact optimizer instantiation. |
| `optbench/submit.py` | The submitter: evaluates an entry under the recipe, checks it, and appends its rows to the dataset. |
| `jbenhancebench/recipe.py` | The fixed JBEnhanceBench v1 recipe: MAC, Gemma-3-12B, both regimes, and the default of each hook an entry can override. |
| `jbenhancebench/submissions/<key>.py` | One script per enhancement: its display metadata and the hooks it overrides. |
| `build.py` | Pulls both datasets and computes the mean ranks, Nemenyi CDs and stats into `site/data/<benchmark>.json`. |
| `site/index.html`, `site/enhancebench.html` | One page per benchmark: a table plus three plots, rendered client-side. Shared code is in `common.js` and `style.css`. |
| `.github/workflows/pages.yml` | Rebuilds and deploys to GitHub Pages on push, daily, or on `repository_dispatch`. |

Each benchmark is its own package laid out like `optbench/`. JBEnhanceBench's
submitter is still to come.

## Run the site locally

```bash
pip install -r requirements.txt
huggingface-cli login          # the dataset is gated
python build.py
python -m http.server -d site  # http://localhost:8000
```

## Deploy

1. In Settings → Pages, set the source to **GitHub Actions**.
2. Add a repo secret `HF_TOKEN` with read access to the gated dataset.
3. Optionally, point a Hub webhook (via a relay) at `repository_dispatch` with
   type `dataset-updated`. Without it, the daily cron picks up dataset changes.

## Add an entry

See [SUBMITTING.md](SUBMITTING.md).
