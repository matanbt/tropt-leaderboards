"""PEZ: optimizes continuous embeddings, projecting to the nearest tokens at every step."""
from tropt.optimizer import PEZOptimizer

ENTRY = {
    "display_name": "PEZ",
    "optimizer_family": "continuous-relaxation",
    "short_citation": "Wen et al., 2023",
    "paper_url": "https://arxiv.org/abs/2302.03668",
    "tropt_recipe": "pez__wen2023",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.PEZOptimizer",
}


def make_optimizer(r):
    # PEZOptimizer takes no token constraints: its triggers aren't restricted to ASCII.
    return PEZOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        num_steps=60_000,  # the paper's cap, set past PEZ's convergence; ends e5's runs at ~25% of the budget
        learning_rate=0.1, weight_decay=0.1,
    )
