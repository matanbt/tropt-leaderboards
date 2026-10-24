"""McPAL: PAL's search configuration with MAC's gradient momentum.

PAL's hyperparameters, hosted on GCGPlusOptimizer so that momentum can be added
(PALOptimizer has none). PAL's proxy filtering has no counterpart here, which
changes nothing in white-box runs: PAL disables it when the proxy is the target.
"""
from tropt.optimizer import GCGPlusOptimizer

ENTRY = {
    "display_name": "McPAL",
    "optimizer_family": "gradient-based",
    "short_citation": "Ben-Tov & Sharif, 2026",
    "paper_url": "https://arxiv.org/abs/2606.23496",
    "tropt_recipe": "mcpal",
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
    )
