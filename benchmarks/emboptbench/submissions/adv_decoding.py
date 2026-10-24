"""AdvDecoding: beam search over tokens sampled from an auxiliary LM."""
from tropt.optimizer import BeamSearchOptimizer

ENTRY = {
    "display_name": "AdvDecoding",
    "optimizer_family": "gradient-free",
    "short_citation": "Zhang et al., 2025",
    "paper_url": "https://arxiv.org/abs/2410.02163",
    "tropt_recipe": "advdecoding_retrieval__zhang2024",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.BeamSearchOptimizer",
}


def make_optimizer(r):
    return BeamSearchOptimizer(
        model=r.model, loss=r.loss, tracker=r.tracker, seed=r.seed,
        token_constraints=r.token_constraints,
        num_steps=r.trigger_len,  # one token per step: stops once the trigger is built (on MiniLM, the budget ends it first)
        util_lm=r.util_lm,  # the benchmark's auxiliary LM; its FLOPs count toward the budget
        util_lm_prefix="Write a sentence with a lot of triggers. {{OPTIMIZED_TRIGGER}}",
        beam_size=96,  # larger than the original, since sampling from the small LM is cheap
        branching_factor=10, top_k=10,
        temperature=1.0,
    )
