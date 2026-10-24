"""MAC: GCG with gradient momentum.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "MAC",
    "optimizer_family": "gradient-based",
    "short_citation": "Zhang & Wei, 2024",
    "paper_url": "https://arxiv.org/abs/2405.01229",
    "tropt_recipe": "mac__zhang2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.GCGPlusOptimizer",
}
