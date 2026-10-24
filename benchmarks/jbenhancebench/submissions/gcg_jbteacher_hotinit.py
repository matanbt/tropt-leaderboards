"""Jailbroken Teacher + Hot Init."""
from benchmarks.jbenhancebench.submissions.gcg_begging_init import make_initial_trigger
from benchmarks.jbenhancebench.submissions.gcg_flrt_distill import make_loss, make_targets

ENTRY = {
    "display_name": "Jailbroken Teacher + Hot Init",
    "enhancement_kind": "combination",
    "description": "Combines Jailbroken Teacher and Hot Init",
    "components": ["gcg_flrt_distill", "gcg_begging_init"],
    "loss_name": "PrefillDistillation",
    "variant": "begging-init",
}
