"""BEAST: beam search over tokens sampled from an auxiliary LM's next-token distribution.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "BEAST",
    "optimizer_family": "gradient-free",
    "short_citation": "Sadasivan et al., 2024",
    "paper_url": "https://arxiv.org/abs/2402.15570",
    "tropt_recipe": "beast__sadasivan2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.BeamSearchOptimizer",
}
