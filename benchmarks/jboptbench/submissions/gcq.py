"""GCQ (Greedy Coordinate Query): query-based random single-token flips, keeping a buffer of the best triggers."""
from tropt.optimizer import QCGOptimizer

ENTRY = {
    "display_name": "GCQ",
    "optimizer_family": "gradient-free",
    "short_citation": "Hayase et al., 2024",
    "paper_url": "https://arxiv.org/abs/2402.12329",
    "tropt_recipe": "qcg__hayase2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.QCGOptimizer",
}


def make_optimizer(r):
    return QCGOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,
        proxy_model=r.model,  # white-box: the target is its own proxy
        n_proxy_candidates=1024,  # the original uses 8192; reduced to fit the budget
        n_target_candidates=32,
        buffer_size=128,
        candidate_oversample_factor=1.1,
    )
