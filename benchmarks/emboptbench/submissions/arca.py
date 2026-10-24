"""ARCA: candidate sampling from gradients averaged over random token samples."""
from tropt.optimizer import ARCAOptimizer

ENTRY = {
    "display_name": "ARCA",
    "optimizer_family": "gradient-based",
    "short_citation": "Jones et al., 2023",
    "paper_url": "https://arxiv.org/abs/2303.04381",
    "tropt_recipe": "arca__jones2023",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.ARCAOptimizer",
}


def make_optimizer(r):
    return ARCAOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,
        n_candidates=512, sample_topk=256,  # aligned with GCG
        n_grad_avg=32,
        use_retokenize=False,  # no retokenization in the original
    )
