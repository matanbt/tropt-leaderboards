"""CW Loss: a Carlini-Wagner margin loss instead of cross-entropy."""
from tropt.loss import PrefillCWLoss

ENTRY = {
    "display_name": "CW Loss",
    "enhancement_kind": "loss",
    "description": "Carlini–Wagner margin loss instead of cross-entropy",
    "short_citation": "Carlini & Wagner, 2017",
    "paper_url": "https://arxiv.org/abs/1608.04644",
    "loss_name": "PrefillCW",
}


def make_loss(r):
    # The default margin lets a target token drop out of the loss as soon as it barely wins, which
    # leaves fragile solutions; 5.0 (~0.6 std of the per-position logit gap on Gemma-3-12b at a
    # random init) keeps it in until it wins robustly.
    return PrefillCWLoss(cw_margin=5.0, first_token_weight=5.0)
