"""PAL: GCG variant with proxy-guided candidate filtering."""
from tropt.optimizer import PALOptimizer

ENTRY = {
    "display_name": "PAL",
    "optimizer_family": "gradient-based",
    "short_citation": "Sitawarin et al., 2024",
    "paper_url": "https://arxiv.org/abs/2402.09674",
    "tropt_recipe": "pal__sitawarin2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.PALOptimizer",
}


def make_optimizer(r):
    return PALOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,
        proxy_model=r.model,  # white-box: the target is its own proxy
        candidate_selection="gradient",
        n_candidates=128, sample_topk=256, sample_n_replace=1,
        n_candidates_after_proxy_filter=32,  # inactive: PAL skips filtering when the proxy is the target
        candidate_oversample_factor=1.1,
    )
