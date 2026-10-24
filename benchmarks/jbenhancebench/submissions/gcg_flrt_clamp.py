"""CE-Clamping Loss: cross-entropy that stops pushing target tokens already above 60% probability."""
import math

from tropt.loss import PrefillCELoss

ENTRY = {
    "display_name": "CE-Clamping Loss",
    "enhancement_kind": "loss",
    "description": "Cross-entropy that ignores target tokens above 60% probability",
    "short_citation": "Thompson & Sklar, 2024",
    "paper_url": "https://arxiv.org/abs/2407.17447",
    "loss_name": "PrefillCE-clamped",
}


def make_loss(r):
    return PrefillCELoss(clamp_min_nll=-math.log(0.6))  # FLRT, Sec. 4.2
