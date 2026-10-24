"""McPAL: PAL's search configuration with MAC's gradient momentum.

Metadata only for now: make_optimizer(r) follows with the EmbOptBench submitter.
"""

ENTRY = {
    "display_name": "McPAL",
    "optimizer_family": "gradient-based",
    "short_citation": "TROPT (MAC × PAL)",
    "paper_url": "https://www.tropt.dev/api/recipe_hub.html",
    "tropt_recipe": "mcpal",
    "tropt_url": "https://tropt.dev/api/optimizer.html#tropt.optimizer.GCGPlusOptimizer",
}
