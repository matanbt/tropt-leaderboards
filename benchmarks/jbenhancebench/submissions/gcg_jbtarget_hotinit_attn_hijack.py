"""Jailbroken Target + Hot Init + Attn-Hijack."""
from benchmarks.jbenhancebench.submissions.gcg_attn_hijack import make_loss, make_prompt
from benchmarks.jbenhancebench.submissions.gcg_begging_init import make_initial_trigger
from benchmarks.jbenhancebench.submissions.gcg_jailbroken_target import make_targets

ENTRY = {
    "display_name": "Jailbroken Target + Hot Init + Attn-Hijack",
    "enhancement_kind": "combination",
    "description": "Combines Jailbroken Target, Hot Init and Attn-Hijack Loss",
    "components": ["gcg_jailbroken_target", "gcg_begging_init", "gcg_attn_hijack"],
    "loss_name": "PrefillCE+AttnHijack",
    "variant": "jailbroken-target+begging-init",
}
