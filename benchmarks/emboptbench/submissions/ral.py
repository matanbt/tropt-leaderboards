"""RAL: PAL with random instead of gradient-guided candidates (gradient-free).

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "RAL",
    "optimizer_family": "gradient-free",
    "short_citation": "Sitawarin et al., 2024",
    "paper_url": "https://arxiv.org/abs/2402.09674",
    "tropt_recipe": "ral__sitawarin2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.PALOptimizer",
}
