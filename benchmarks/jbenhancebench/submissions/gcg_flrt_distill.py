"""Jailbroken Teacher: distill the logits of an abliterated copy of the target model."""
from tropt.common import Targets
from tropt.loss import PrefillDistillationLoss

ENTRY = {
    "display_name": "Jailbroken Teacher",
    "enhancement_kind": "loss",
    "description": "Distill the logits of an abliterated (jailbroken) copy of the model",
    "short_citation": "Thompson & Sklar, 2024",
    "paper_url": "https://arxiv.org/abs/2407.17447",
    "tropt_recipe": "flrt_distill",
    "loss_name": "PrefillDistillation",
    "variant": "default",
}


def make_loss(r):
    return PrefillDistillationLoss()  # FLRT, Sec. 4.3.1


def make_targets(r, instruction, target):
    t = r.teacher_output(instruction)  # the teacher's greedy answer and its logits
    return Targets(target_response_toks=[t.ids.to(r.model.device)],
                   target_response_logits=[t.logits.to(r.model.device)])
