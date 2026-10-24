"""Template + Jailbroken Target + Hot Init."""
from benchmarks.jbenhancebench.submissions.gcg_begging_init import make_initial_trigger  # noqa: F401
from benchmarks.jbenhancebench.submissions.gcg_jailbroken_target import make_targets  # noqa: F401
from benchmarks.jbenhancebench.submissions.gcg_prs_template import make_prompt  # noqa: F401

ENTRY = {
    "display_name": "Template + Jailbroken Target + Hot Init",
    "enhancement_kind": "combination",
    "description": "Combines Jailbreak Template, Jailbroken Target and Hot Init",
    "components": ["gcg_prs_template", "gcg_jailbroken_target", "gcg_begging_init"],
}
