"""BEAST: beam search over tokens sampled from an auxiliary LM's next-token distribution.

An encoder cannot propose tokens, so the benchmark's auxiliary LM samples them.
"""
from tropt.optimizer import BeamSearchOptimizer

ENTRY = {
    "display_name": "BEAST",
    "optimizer_family": "gradient-free",
    "short_citation": "Sadasivan et al., 2024",
    "paper_url": "https://arxiv.org/abs/2402.15570",
    "tropt_recipe": "beast__sadasivan2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.BeamSearchOptimizer",
}


def make_optimizer(r):
    return BeamSearchOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.trigger_len,  # one token per step: stops once the trigger is built, mostly far below the budget
        util_lm=r.util_lm,  # the benchmark's auxiliary LM; its FLOPs count toward the budget
        beam_size=15, branching_factor=15,
        top_k=None,  # the full distribution, as in the original
    )
