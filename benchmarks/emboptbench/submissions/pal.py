"""PAL: GCG variant with proxy-guided candidate filtering.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "PAL",
    "optimizer_family": "gradient-based",
    "short_citation": "Sitawarin et al., 2024",
    "paper_url": "https://arxiv.org/abs/2402.09674",
    "tropt_recipe": "pal__sitawarin2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.PALOptimizer",
}
