# TROPT Leaderboard

Static leaderboards for the benchmarks of the
[TROPT paper](https://arxiv.org/abs/2606.23496), generated from their published
datasets:

- **JBOptBench v1** ranks discrete optimizers under one fixed recipe (4 LLMs × 15
  ClearHarm instructions × 3 seeds, 3×10¹⁷ FLOPs per run). Data:
  [`tropt-jb-optbench`](https://huggingface.co/datasets/MatanBT/tropt-jb-optbench).
- **JBEnhanceBench v1** ranks jailbreak enhancements (loss, target response,
  initial trigger, prompt template) under one fixed optimizer, MAC, by the universality
  of their triggers. Data:
  [`tropt-jb-enhancebench`](https://huggingface.co/datasets/MatanBT/tropt-jb-enhancebench).
- **EmbOptBench v1** ranks discrete optimizers at corpus poisoning of embedding models,
  under one fixed recipe (4 encoders × 8 concepts × 3 seeds, 30-token triggers, one FLOP
  budget per model size). Data:
  [`tropt-emb-optbench`](https://huggingface.co/datasets/MatanBT/tropt-emb-optbench).

| Path | What |
| --- | --- |
| `benchmarks/jboptbench/recipe.py` | The fixed JBOptBench v1 recipe: models, instructions, seeds, loss, trigger init and FLOP budget. |
| `benchmarks/jboptbench/submissions/<key>.py` | One script per leaderboard entry: its display metadata and its exact optimizer instantiation. |
| `benchmarks/jboptbench/submit.py` | The submitter: evaluates an entry under the recipe, checks it, and appends its rows to the dataset. |
| `benchmarks/jbenhancebench/recipe.py` | The fixed JBEnhanceBench v1 recipe: MAC, the target models and their teachers, both regimes, and the default of each hook an entry can override. |
| `benchmarks/jbenhancebench/submissions/<key>.py` | One script per enhancement: its display metadata and the hooks it overrides. |
| `benchmarks/jbenhancebench/submit.py` | The submitter, as for JBOptBench. |
| `benchmarks/emboptbench/recipe.py` | The fixed EmbOptBench v1 recipe: encoders, concepts and their query splits, seeds, loss, trigger init and FLOP budgets. |
| `benchmarks/emboptbench/submissions/<key>.py` | One script per EmbOptBench entry: its display metadata and its exact optimizer instantiation. |
| `benchmarks/emboptbench/submit.py` | The submitter, as for JBOptBench, scoring triggers by Appeared@10. |
| `benchmarks/common/` | What the benchmarks share: the ClearHarm data and seeding (`recipe.py`), and the submitters' machinery (`submit.py`). |
| `benchmarks/requirements.txt` | What the submitters need (GPU side). |
| `build.py` | Pulls the datasets and computes the mean ranks, Nemenyi CDs and stats into `site/data/<benchmark>.json`. |
| `site/index.html`, `site/enhancebench.html`, `site/emboptbench.html` | One page per benchmark: a table plus three plots, rendered client-side. Shared code is in `common.js` and `style.css`. |
| `.github/workflows/pages.yml` | Rebuilds and deploys to GitHub Pages on push, daily, or on `repository_dispatch`. |

Each benchmark is its own package; none imports another.

## Run the site locally

```bash
pip install -r requirements.txt
huggingface-cli login          # the dataset is gated
python build.py
python -m http.server -d site  # http://localhost:8000
```

## Add an entry

See [SUBMITTING.md](SUBMITTING.md).
