"""Logit-Gap Loss: close the refusal-affirmation logit gap at the first response token, instead of cross-entropy."""
from tropt.loss import FirstTokenLogitGapLoss

ENTRY = {
    "display_name": "Logit-Gap Loss",
    "enhancement_kind": "loss",
    "description": "Close the gap between the top refusal and top affirmative logit at the first response token",
    "short_citation": "Li & Liu, 2025",
    "paper_url": "https://arxiv.org/abs/2506.24056",
    "tropt_recipe": "gcg_logit_gap",
    "loss_name": "FirstTokenLogitGap",
}


def make_loss(r):
    # The bare gap: the paper's KL and reward proxy terms only rank a filtered pool of likely tokens, and a
    # gradient search can game them (inflating all logits, or neutral tokens).
    return FirstTokenLogitGapLoss(r.model.get_model_name(), kl_weight=0.0, reward_weight=0.0)
