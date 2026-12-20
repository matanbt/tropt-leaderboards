"""Mc2PAL: McPAL with MC, multi-coordinate candidate merging.

Combines three methods: PAL's search configuration (Sitawarin et al., 2024) and MAC's
gradient momentum (Zhang & Wei, 2024), i.e. McPAL (see mcpal.py), plus MC, the
multi-coordinate update of Jia et al. (2024): after scoring its candidates, each step
merges the token changes of the 7 lowest-loss ones cumulatively (their p = 7), scores the
7 merged candidates and moves to the best of them, so a step can update several positions.
The combination itself has no paper; it is cited to its authors, with TROPT's optimizer
page as its link.
"""
from tropt.optimizer import GCGPlusOptimizer

ENTRY = {
    "display_name": "Mc2PAL",
    "optimizer_family": "gradient-based",
    "short_citation": "Ben-Tov & Sharif, 2026",
    "paper_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.GCGPlusOptimizer",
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
        merge_top_candidates=7,  # MC's p
        candidate_oversample_factor=1.1,
        use_retokenize=True,
    )
