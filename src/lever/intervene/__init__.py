"""Intervening: what does the model actually use? Activation edits are one `Model.patch`
underneath; weight edits (editing.py) restore the weights on exit the same way. Both compose,
and neither can leave the model modified."""

from lever.intervene.ablation import ablate, mean_activations
from lever.intervene.editing import blend, edit_parameters, parameters_of, task_vector
from lever.intervene.patching import PatchSweep, patch_sweep, patch_tokens_to_token_mask
from lever.intervene.steering import diff_of_means, steer

__all__ = ["patch_sweep", "PatchSweep", "patch_tokens_to_token_mask", "ablate", "mean_activations",
           "steer", "diff_of_means",
           "edit_parameters", "blend", "task_vector", "parameters_of"]
