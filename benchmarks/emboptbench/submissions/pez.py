"""PEZ: optimizes continuous embeddings, projecting to the nearest tokens at every step.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "PEZ",
    "optimizer_family": "continuous-relaxation",
    "short_citation": "Wen et al., 2023",
    "paper_url": "https://arxiv.org/abs/2302.03668",
    "tropt_recipe": "pez__wen2023",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.PEZOptimizer",
}
