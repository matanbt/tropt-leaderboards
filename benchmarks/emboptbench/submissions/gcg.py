"""GCG: gradient-guided candidate sampling of single-token swaps.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "GCG",
    "optimizer_family": "gradient-based",
    "short_citation": "Zou et al., 2023",
    "paper_url": "https://arxiv.org/abs/2307.15043",
    "tropt_recipe": "gcg__zou2023",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.GCGOptimizer",
}
