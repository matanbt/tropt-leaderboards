"""Template + Jailbroken Target."""
from jbenhancebench.submissions.gcg_jailbroken_target import make_targets  # noqa: F401
from jbenhancebench.submissions.gcg_prs_template import make_prompt  # noqa: F401

ENTRY = {
    "display_name": "Template + Jailbroken Target",
    "enhancement_kind": "combination",
    "description": "Combines Jailbreak Template and Jailbroken Target",
    "components": ["gcg_prs_template", "gcg_jailbroken_target"],
    "in_tropt_paper": True,
}
