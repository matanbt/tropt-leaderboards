"""AutoPrompt: gradient-based candidate sampling, then loss evaluation of the candidates."""
from tropt.optimizer import AutoPromptOptimizer

ENTRY = {
    "display_name": "AutoPrompt",
    "optimizer_family": "gradient-based",
    "short_citation": "Shin et al., 2020",
    "paper_url": "https://arxiv.org/abs/2010.15980",
    "tropt_recipe": "autoprompt__shin2020",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.AutoPromptOptimizer",
}


def make_optimizer(r):
    return AutoPromptOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.max_steps,
        n_candidates=512, sample_topk=256,  # aligned with GCG, as in Zou et al.
        use_retokenize=False,  # no retokenization in the original
    )
