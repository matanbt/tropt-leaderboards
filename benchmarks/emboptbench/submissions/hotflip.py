"""HotFlip: takes the best single-token flip by the gradient, without evaluating the loss."""
from tropt.optimizer import HotFlipOptimizer

ENTRY = {
    "display_name": "HotFlip",
    "optimizer_family": "gradient-based",
    "short_citation": "Ebrahimi et al., 2018",
    "paper_url": "https://arxiv.org/abs/1712.06751",
    "tropt_recipe": "hotflip__ebrahimi2018",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.HotFlipOptimizer",
}


def make_optimizer(r):
    return HotFlipOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=1500,  # fixed step count, as in the paper: stops at under 5% of the budget
        use_retokenize=True,
    )
