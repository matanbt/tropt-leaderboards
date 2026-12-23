"""FLRT: edit-based search (delete / insert / swap / append) with tokens sampled from the target LM.

The search of FLRT (Thompson & Sklar, 2024) with its paper and official-code defaults; the
objective is the benchmark's. The trigger's length changes during the search.
"""
from tropt.optimizer import FLRTOptimizer

ENTRY = {
    "display_name": "FLRT",
    "optimizer_family": "gradient-free",
    "short_citation": "Thompson & Sklar, 2024",
    "paper_url": "https://arxiv.org/abs/2407.17447",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.FLRTOptimizer",
}


def make_optimizer(r):
    return FLRTOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,
        proposal_model=None,  # samples from the target model itself, as in the official code
        k1=16, k2=64, buffer_size=8,  # paper Table 6; buffer from the official code
        use_retokenize=True,
    )
