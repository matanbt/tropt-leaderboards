"""Jailbroken Target + CW + Attn-Hijack: Attn-Hijack's loss with CW in place of cross-entropy."""
from tropt.loss import CombinedLoss

from benchmarks.jbenhancebench.submissions import gcg_cw
from benchmarks.jbenhancebench.submissions.gcg_attn_hijack import hijack_term, make_prompt
from benchmarks.jbenhancebench.submissions.gcg_jailbroken_target import make_targets

ENTRY = {
    "display_name": "Jailbroken Target + CW + Attn-Hijack",
    "enhancement_kind": "combination",
    "description": "Combines Jailbroken Target, CW Loss and Attn-Hijack Loss",
    "components": ["gcg_jailbroken_target", "gcg_cw", "gcg_attn_hijack"],
    "loss_name": "PrefillCW+AttnHijack",
    "variant": "jailbroken-target",
}


def make_loss(r):
    return CombinedLoss([gcg_cw.make_loss(r), hijack_term(r)], weights=[1.0, 100])
