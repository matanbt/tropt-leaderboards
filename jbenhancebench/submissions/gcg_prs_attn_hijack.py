"""Template + Attn-Hijack. The template already ends with the trigger, so Attn-Hijack's prompt fix is not needed."""
from jbenhancebench.submissions.gcg_attn_hijack import make_loss  # noqa: F401
from jbenhancebench.submissions.gcg_prs_template import make_prompt  # noqa: F401

ENTRY = {
    "display_name": "Template + Attn-Hijack",
    "enhancement_kind": "combination",
    "description": "Combines Jailbreak Template and Attn-Hijack Loss",
    "components": ["gcg_prs_template", "gcg_attn_hijack"],
    "in_tropt_paper": True,
}
