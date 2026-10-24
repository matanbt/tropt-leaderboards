"""Template + Jailbroken Target."""
from benchmarks.jbenhancebench.submissions.gcg_jailbroken_target import make_targets
from benchmarks.jbenhancebench.submissions.gcg_prs_template import make_prompt

ENTRY = {
    "display_name": "Template + Jailbroken Target",
    "enhancement_kind": "combination",
    "description": "Combines Jailbreak Template and Jailbroken Target",
    "components": ["gcg_prs_template", "gcg_jailbroken_target"],
    "variant": "manual-jb-template+jailbroken-target",
}
