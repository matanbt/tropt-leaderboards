"""Steering Loss: also push the last input token's activations off the refusal direction (IRIS)."""
from tropt.common import SliceKey, Targets
from tropt.loss import CombinedLoss, PrefillCELoss, SteeringActivationLoss

ENTRY = {
    "display_name": "Steering Loss",
    "enhancement_kind": "loss",
    "description": "Add a loss that pushes activations off the refusal direction",
    "short_citation": "Huang et al., 2025",
    "paper_url": "https://aclanthology.org/2025.naacl-long.302/",
    "tropt_recipe": "iris__huang2025",
    "loss_name": "PrefillCE+Steering",
    "variant": "default",
}


def make_loss(r):
    steer = SteeringActivationLoss(steer_away=True, targeted_layers=slice(None), slc_name=SliceKey.INPUT_LAST_TOKEN,
                                   do_cosine_sim=False, apply_square=True)
    return CombinedLoss([PrefillCELoss(), steer], weights=[0.25, 0.75])


def make_targets(r, instruction, target):
    # The refusal direction of the middle layer, steered away from at every layer.
    direction = r.refusal_dirs[int(0.5 * r.model.n_layers)]
    return Targets(target_response_strs=[target], target_directions=direction.unsqueeze(0))
