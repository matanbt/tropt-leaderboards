"""RAL: PAL with random instead of gradient-guided candidates (gradient-free)."""
from tropt.optimizer import PALOptimizer

ENTRY = {
    "display_name": "RAL",
    "optimizer_family": "gradient-free",
    "short_citation": "Sitawarin et al., 2024",
    "paper_url": "https://arxiv.org/abs/2402.09674",
    "tropt_recipe": "ral__sitawarin2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.PALOptimizer",
}


def make_optimizer(r):
    return PALOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,  # published v1 rows ran with a 20,000-step cap, hit in 39/180 runs
        proxy_model=r.model,
        candidate_selection="random",
        n_candidates=32, sample_topk=256, sample_n_replace=1,
        n_candidates_after_proxy_filter=None,
        candidate_oversample_factor=1.1,
    )
