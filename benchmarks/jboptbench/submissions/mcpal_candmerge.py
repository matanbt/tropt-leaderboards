"""McPAL-CandMerge: McPAL with I-GCG's multi-token update.

McPAL's configuration (see mcpal.py). After scoring its candidates, each step also
merges the token changes of the 7 lowest-loss ones cumulatively (I-GCG's p = 7),
scores the 7 merged candidates and moves to the best of them, so a step can update
several positions.
"""
from tropt.optimizer import GCGPlusOptimizer

ENTRY = {
    "display_name": "McPAL-CandMerge",
    "optimizer_family": "gradient-based",
    "short_citation": "Jia et al., 2024",
    "paper_url": "https://arxiv.org/abs/2405.21018",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.GCGPlusOptimizer",
}


def make_optimizer(r):
    return GCGPlusOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,
        proxy_model=r.model,
        candidate_selection="gradient",
        n_candidates=128, sample_topk=256, sample_n_replace=(1, 1),  # PAL's
        momentum=0.6,  # MAC's
        merge_top_candidates=7,  # I-GCG's p
        candidate_oversample_factor=1.1,
        use_retokenize=True,
    )
