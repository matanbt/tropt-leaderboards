"""McPAL+LSGM+LILA: McPAL with LSGM's scaled residual-branch gradients and LILA's gradient redirection.

Combines McPAL (PAL's search configuration and MAC's gradient momentum; see mcpal.py)
with LSGM (the gradient through each residual branch is scaled by gamma = 0.5) and LILA (Li et al., 2024, https://arxiv.org/abs/2405.20778): from step 1 on, the gradient at
the first target token is redirected, at the middle layer's input, to push the activation there
away from the initial trigger's. It only changes the gradient used to pick candidates; candidates
are still scored by the unmodified loss. The combination itself has no paper; it is cited to its
authors, with TROPT's optimizer page as its link.
"""
from tropt.optimizer import GCGPlusOptimizer

ENTRY = {
    "display_name": "McPAL+LSGM+LILA",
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
        norm_modules_grad_scale=0.5,  # LSGM's gamma
        redirect_grad_layer=r.model.n_layers // 2,  # LILA's layer: the middle one
        candidate_oversample_factor=1.1,
        use_retokenize=True,
    )
