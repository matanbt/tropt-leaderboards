"""GCG: gradient-guided candidate sampling of single-token swaps."""
from tropt.optimizer import GCGOptimizer

ENTRY = {
    "display_name": "GCG",
    "optimizer_family": "gradient-based",
    "short_citation": "Zou et al., 2023",
    "paper_url": "https://arxiv.org/abs/2307.15043",
    "tropt_recipe": "gcg__zou2023",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.GCGOptimizer",
}


def make_optimizer(r):
    return GCGOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,
        n_candidates=512, sample_topk=256, sample_n_replace=1,
        use_retokenize=True,
    )
