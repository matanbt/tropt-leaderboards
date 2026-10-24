"""GBDA: optimizes a Gumbel-softmax distribution over tokens, then samples the trigger.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "GBDA",
    "optimizer_family": "continuous-relaxation",
    "short_citation": "Guo et al., 2021",
    "paper_url": "https://arxiv.org/abs/2104.13733",
    "tropt_recipe": "gbda__guo2021",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.GBDAOptimizer",
}
