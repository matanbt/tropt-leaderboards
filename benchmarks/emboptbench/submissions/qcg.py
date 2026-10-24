"""QCG: query-based random single-token flips, keeping a buffer of the best triggers.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "QCG",
    "optimizer_family": "gradient-free",
    "short_citation": "Hayase et al., 2024",
    "paper_url": "https://arxiv.org/abs/2402.12329",
    "tropt_recipe": "qcg__hayase2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.QCGOptimizer",
}
