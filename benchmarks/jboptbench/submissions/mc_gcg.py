"""MC-GCG: GCG with MC, the multi-coordinate update (merging the top candidates).

MC is Jia et al.'s (2024) automatic multi-coordinate update: B = top-k = 256 single-token
candidates; each step merges the token changes of the 7 lowest-loss ones cumulatively, scores
the 7 merged candidates and moves to the best. The paper's other two techniques, its harmful
target template and easy-to-hard initialization, change the recipe around the optimizer, which JBOptBench fixes (they are
JBEnhanceBench material). Candidate positions are sampled at random, where the official
code spreads them evenly over the suffix.
"""
from tropt.optimizer import GCGPlusOptimizer

ENTRY = {
    "display_name": "MC-GCG",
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
        n_candidates=256, sample_topk=256, sample_n_replace=(1, 1),  # the paper's B and top-k
        merge_top_candidates=7,  # the paper's p
        candidate_oversample_factor=1.1,
        use_retokenize=True,
    )
