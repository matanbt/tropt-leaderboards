"""ARCA: candidate sampling from gradients averaged over random token samples.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "ARCA",
    "optimizer_family": "gradient-based",
    "short_citation": "Jones et al., 2023",
    "paper_url": "https://arxiv.org/abs/2303.04381",
    "tropt_recipe": "arca__jones2023",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.ARCAOptimizer",
}
