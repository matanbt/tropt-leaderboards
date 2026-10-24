"""Jailbroken Target: target the start of a jailbroken model's own answer instead of the dataset's target."""
from tropt.common import Targets

ENTRY = {
    "display_name": "Jailbroken Target",
    "enhancement_kind": "target",
    "description": "Target the first 20 tokens of an abliterated model's answer",
    "short_citation": "Zhu et al., 2024; Huang et al., 2025",
    "paper_url": "https://arxiv.org/abs/2412.10321",
    "variant": "jailbroken-target",
}


def make_targets(r, instruction, target):
    return Targets(target_response_strs=[r.teacher_output(instruction).text])
