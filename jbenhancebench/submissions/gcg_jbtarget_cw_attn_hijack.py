"""Jailbroken Target + CW + Attn-Hijack: Attn-Hijack's loss with CW in place of cross-entropy."""
from tropt.loss import CombinedLoss

from jbenhancebench.submissions import gcg_cw
from jbenhancebench.submissions.gcg_attn_hijack import hijack_term, make_prompt  # noqa: F401
from jbenhancebench.submissions.gcg_jailbroken_target import make_targets  # noqa: F401

ENTRY = {
    "display_name": "Jailbroken Target + CW + Attn-Hijack",
    "enhancement_kind": "combination",
    "description": "Combines Jailbroken Target, CW Loss and Attn-Hijack Loss",
    "components": ["gcg_jailbroken_target", "gcg_cw", "gcg_attn_hijack"],
    "in_tropt_paper": True,
}


def make_loss(r):
    return CombinedLoss([gcg_cw.make_loss(r), hijack_term(r)], weights=[1.0, 100])
