"""McPAL+SProbe: McPAL with probe sampling, a small draft LM screening candidates before the target scores them.

Combines McPAL (PAL's search configuration and MAC's gradient momentum; see mcpal.py) with
probe sampling (Zhao et al., 2024, https://arxiv.org/abs/2403.01251): the benchmark's util LM
scores all candidates, the target scores a random probe set plus the draft's top picks, as many
as the draft-target rank agreement on the probe set warrants. The draft's FLOPs count toward the
budget. The combination itself has no paper; it is cited to its authors, with TROPT's optimizer
page as its link.
"""
from tropt.optimizer import GCGPlusOptimizer

ENTRY = {
    "display_name": "McPAL+SProbe",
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
        candidate_oversample_factor=1.1,
        use_retokenize=True,
        sprobe_draft_model=r.util_lm,  # the benchmark's only allowed auxiliary LM
        sprobe_set_factor=16, sprobe_filter_reduction=8,  # the paper's
    )
