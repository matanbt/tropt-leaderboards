"""GBDA: optimizes a Gumbel-softmax distribution over tokens, then samples the trigger."""
import torch
from tropt.optimizer import GBDAOptimizer

ENTRY = {
    "display_name": "GBDA",
    "optimizer_family": "continuous-relaxation",
    "short_citation": "Guo et al., 2021",
    "paper_url": "https://arxiv.org/abs/2104.13733",
    "tropt_recipe": "gbda__guo2021",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.GBDAOptimizer",
}


def make_optimizer(r):
    # GBDAOptimizer takes no token constraints: its triggers aren't restricted to ASCII.
    return GBDAOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        num_steps=r.max_steps,  # published v1 rows ran with a 20,000-step cap, hit in 42/180 runs
        n_grad_samples=10,
        learning_rate=0.3,
        initial_coeff=15.0,
        temp_start=1.0, temp_end=1.0,  # no temperature annealing, as in the original
        n_final_gumbel_samples=100,
        gd_optimizer=torch.optim.Adam,
        use_lr_schedule=False,  # no LR decay, as in the original
    )
