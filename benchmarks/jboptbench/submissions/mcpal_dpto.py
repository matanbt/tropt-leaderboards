"""McPAL-DPTO: McPAL with DPTO's direction-priority top-k.

Combines McPAL (PAL's search configuration and MAC's gradient momentum; see mcpal.py) with
DPTO, the Direction-Priority Token Optimization of TAO-Attack (Xu et al., 2026,
https://arxiv.org/abs/2603.03081): each position's top-k is ranked by the cosine between
the descent direction and the embedding step e_v - e_cur, and tokens are sampled from it by
softmax(score / gamma), gamma = 0.5 (the paper's). TAO's two-stage loss is not part of it,
as JBOptBench fixes the loss. The combination itself has no paper; it is cited to its
authors, with TROPT's optimizer page as its link.
"""
from tropt.optimizer import GCGPlusOptimizer

ENTRY = {
    "display_name": "McPAL-DPTO",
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
        candidate_by_grad_dir=True, sample_temperature=0.5,  # DPTO's, gamma = 0.5
        candidate_oversample_factor=1.1,
        use_retokenize=True,
    )
