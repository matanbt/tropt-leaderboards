"""AdvDecoding: beam search over tokens sampled from an auxiliary LM.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "AdvDecoding",
    "optimizer_family": "gradient-free",
    "short_citation": "Zhang et al., 2025",
    "paper_url": "https://arxiv.org/abs/2410.02163",
    "tropt_recipe": "advdecoding_retrieval__zhang2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.BeamSearchOptimizer",
}
