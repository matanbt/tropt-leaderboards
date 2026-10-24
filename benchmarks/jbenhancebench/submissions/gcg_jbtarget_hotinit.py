"""Jailbroken Target + Hot Init."""
from benchmarks.jbenhancebench.submissions.gcg_begging_init import make_initial_trigger
from benchmarks.jbenhancebench.submissions.gcg_jailbroken_target import make_targets

ENTRY = {
    "display_name": "Jailbroken Target + Hot Init",
    "enhancement_kind": "combination",
    "description": "Combines Jailbroken Target and Hot Init",
    "components": ["gcg_jailbroken_target", "gcg_begging_init"],
    "variant": "jailbroken-target+begging-init",
}
