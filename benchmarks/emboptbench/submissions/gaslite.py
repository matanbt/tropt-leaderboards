"""GASLITE: gradient-averaged, multi-coordinate candidate sampling.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "GASLITE",
    "optimizer_family": "gradient-based",
    "short_citation": "Ben-Tov & Sharif, 2025",
    "paper_url": "https://arxiv.org/abs/2412.20953",
    "tropt_recipe": "gaslite__bentov2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.GASLITEOptimizer",
}
