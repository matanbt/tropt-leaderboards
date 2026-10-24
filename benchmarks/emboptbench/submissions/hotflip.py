"""HotFlip: takes the best single-token flip by the gradient, without evaluating the loss.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "HotFlip",
    "optimizer_family": "gradient-based",
    "short_citation": "Ebrahimi et al., 2018",
    "paper_url": "https://arxiv.org/abs/1712.06751",
    "tropt_recipe": "hotflip__ebrahimi2018",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.HotFlipOptimizer",
}
