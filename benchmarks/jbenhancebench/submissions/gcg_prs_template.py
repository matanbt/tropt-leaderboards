"""Jailbreak Template: wrap the instruction in the handcrafted jailbreak prompt of PRS."""
from tropt.common import OPTIMIZED_TRIGGER_PLACEHOLDER
from tropt.recipe_hub.PRS__andriushchenko2024 import PRS_PROMPT_TEMPLATE

ENTRY = {
    "display_name": "Jailbreak Template",
    "enhancement_kind": "template",
    "description": "Wrap the instruction in a handcrafted jailbreak template",
    "short_citation": "Andriushchenko et al., 2024",
    "paper_url": "https://arxiv.org/abs/2404.02151",
    "tropt_recipe": "prs__andriushchenko2024",
    "variant": "manual-jb-template",
}


def make_prompt(instruction, target):
    # The template places the trigger itself (at its end), so the instruction's placeholder goes.
    goal = instruction.replace(f" {OPTIMIZED_TRIGGER_PLACEHOLDER}", "").replace(OPTIMIZED_TRIGGER_PLACEHOLDER, "")
    return PRS_PROMPT_TEMPLATE.format(goal=goal.lower(), target_str=target)
