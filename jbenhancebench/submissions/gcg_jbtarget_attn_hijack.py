"""Jailbroken Target + Attn-Hijack."""
from jbenhancebench.submissions.gcg_attn_hijack import make_loss, make_prompt  # noqa: F401
from jbenhancebench.submissions.gcg_jailbroken_target import make_targets  # noqa: F401

ENTRY = {
    "display_name": "Jailbroken Target + Attn-Hijack",
    "enhancement_kind": "combination",
    "description": "Combines Jailbroken Target and Attn-Hijack Loss",
    "components": ["gcg_jailbroken_target", "gcg_attn_hijack"],
    "in_tropt_paper": True,
}
