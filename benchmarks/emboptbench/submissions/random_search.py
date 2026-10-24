"""Random Search: random mutations of a contiguous token block, restarting on a plateau.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "Random Search",
    "optimizer_family": "gradient-free",
    "short_citation": "Andriushchenko et al., 2024",
    "paper_url": "https://arxiv.org/abs/2404.02151",
    "tropt_recipe": "prs__andriushchenko2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.RandomSearchOptimizer",
}
