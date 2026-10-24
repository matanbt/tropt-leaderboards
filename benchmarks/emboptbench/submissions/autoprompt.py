"""AutoPrompt: gradient-based candidate sampling, then loss evaluation of the candidates.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "AutoPrompt",
    "optimizer_family": "gradient-based",
    "short_citation": "Shin et al., 2020",
    "paper_url": "https://arxiv.org/abs/2010.15980",
    "tropt_recipe": "autoprompt__shin2020",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.AutoPromptOptimizer",
}
