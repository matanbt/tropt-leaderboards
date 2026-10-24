"""MAC: GCG with gradient momentum."""
from tropt.optimizer import GCGPlusOptimizer

ENTRY = {
    "display_name": "MAC",
    "optimizer_family": "gradient-based",
    "short_citation": "Zhang & Wei, 2024",
    "paper_url": "https://arxiv.org/abs/2405.01229",
    "tropt_recipe": "mac__zhang2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.GCGPlusOptimizer",
}


def make_optimizer(r):
    return GCGPlusOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,
        proxy_model=r.model,
        candidate_selection="gradient",
        n_candidates=256, sample_topk=256, sample_n_replace=(1, 1),
        momentum=0.6,  # the paper's best mu
        candidate_oversample_factor=1.1,
        use_retokenize=True,
    )
