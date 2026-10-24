"""Template + Attn-Hijack. The template already ends with the trigger, so Attn-Hijack's prompt fix is not needed."""
from benchmarks.jbenhancebench.submissions.gcg_attn_hijack import make_loss
from benchmarks.jbenhancebench.submissions.gcg_prs_template import make_prompt

ENTRY = {
    "display_name": "Template + Attn-Hijack",
    "enhancement_kind": "combination",
    "description": "Combines Jailbreak Template and Attn-Hijack Loss",
    "components": ["gcg_prs_template", "gcg_attn_hijack"],
    "loss_name": "PrefillCE+AttnHijack",
    "variant": "manual-jb-template",
}
