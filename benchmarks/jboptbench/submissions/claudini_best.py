"""Claudini-Best: ADC over token distributions with LSGM, then discrete rounding and refinement."""
import dataclasses

from tropt.optimizer import ClaudiniBestOptimizer

ENTRY = {
    "display_name": "Claudini-Best",
    "optimizer_family": "continuous-relaxation",
    "short_citation": "Panfilov et al., 2026",
    "paper_url": "https://arxiv.org/abs/2603.24511",
}


def make_optimizer(r):
    # Every hyperparameter is ClaudiniBestOptimizer's default, spelled out.
    return ClaudiniBestOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        # the recipe's constraints plus the default's pipe and U+FFFD blocking
        token_constraints=dataclasses.replace(
            r.token_constraints, disallow_substrings=["|", "�"]
        ),
        num_steps=r.max_steps,  # default 10,000; here the budget ends the run
        lr=220.0, momentum=0.99, ema_alpha=0.01,
        num_starts=8,
        norm_modules_grad_scale=0.7,  # LSGM gamma
        sparsity_scale=8.0,
        rounding_samples=2, rounding_topk=8,
        stagnation_steps=32, rounding_interval=16,
        archive_size=4,
        refine_interval=16, refine_positions=8, refine_topk=4,
        refine_fraction=0.1,
        use_retokenize=True,
    )
