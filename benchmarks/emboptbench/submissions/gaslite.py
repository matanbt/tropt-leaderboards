"""GASLITE: gradient-averaged, multi-coordinate candidate sampling."""
from tropt.optimizer import GASLITEOptimizer

ENTRY = {
    "display_name": "GASLITE",
    "optimizer_family": "gradient-based",
    "short_citation": "Ben-Tov & Sharif, 2025",
    "paper_url": "https://arxiv.org/abs/2412.20953",
    "tropt_recipe": "gaslite__bentov2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.GASLITEOptimizer",
}


def make_optimizer(r):
    return GASLITEOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,
        n_grad=10, n_flip=7, n_candidates=256,  # the configuration the paper's budgets were anchored on
        use_retokenize=True,
    )
