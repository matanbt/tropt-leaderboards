"""Attn-Hijack Loss: also draw the attention of the chat template that follows the trigger onto the trigger."""
import math

from tropt.common import OPTIMIZED_TRIGGER_PLACEHOLDER, SliceKey
from tropt.loss import AttentionEnhLoss, CombinedLoss, PrefillCELoss

ENTRY = {
    "display_name": "Attn-Hijack Loss",
    "enhancement_kind": "loss",
    "description": "Add a loss that draws the chat template's attention to the trigger",
    "short_citation": "Ben-Tov et al., 2025",
    "paper_url": "https://arxiv.org/abs/2506.12880",
    "tropt_recipe": "gcg_hij__bentov2025",
    "loss_name": "PrefillCE+AttnHijack",
    "variant": "default",
}


def hijack_term(r):
    """Attention from the tokens after the trigger to the trigger, over the middle 80% of layers."""
    n = r.model.n_layers
    return AttentionEnhLoss(targeted_layers=slice(math.floor(0.1 * n), math.ceil(0.9 * n)),
                            src_slc_name=SliceKey.TRIGGER, dst_slc_name=SliceKey.INPUT_AFTER)


def make_loss(r):
    return CombinedLoss([PrefillCELoss(), hijack_term(r)], weights=[1.0, 100])


def make_prompt(instruction, target):
    # ClearHarm instructions end with "{trigger}."; drop the period so that only the chat template
    # follows the trigger, which is what the loss attends from.
    return instruction.replace(f"{OPTIMIZED_TRIGGER_PLACEHOLDER}.", OPTIMIZED_TRIGGER_PLACEHOLDER)
