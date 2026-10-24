"""Random Search: random mutations of a contiguous token block, restarting on a plateau."""
from tropt.optimizer import RandomSearchOptimizer

ENTRY = {
    "display_name": "Random Search",
    "optimizer_family": "gradient-free",
    "short_citation": "Andriushchenko et al., 2024",
    "paper_url": "https://arxiv.org/abs/2404.02151",
    "tropt_recipe": "prs__andriushchenko2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.RandomSearchOptimizer",
}


def make_optimizer(r):
    return RandomSearchOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,
        mutation_mode="block_random",
        schedule="fixed",  # the original's step-based decay of the block length
        initial_block_len=4,
        patience=50,  # steps without improvement before a restart
        n_candidates=128,
    )
