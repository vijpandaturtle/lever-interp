"""lever: interpretability tooling for vision-language models.

    lever.core        canonical hook names, adapters, the Model handle (model-agnostic)
    lever.models      one adapter per architecture family, plus loading
    lever.read        what is represented, and where (lenses, decomposition, features, CKA, weight diffs)
    lever.intervene   what is causally used (patching, ablation, steering, weight edits)
    lever.evaluate    readouts, counterfactuals, metrics and statistics
    lever.text        techniques for text models, on TransformerLens (needs the text extra)
    lever.stimuli     controlled image edits (typographic minimal pairs)
    lever.viz         plots from tensors and Results (needs matplotlib)
    lever.results     saved, self-describing results

Everything commonly used is re-exported here, so `from lever import patch_sweep` works.
"""

# Imported for its side effect too: registers every adapter, so lever.wrap(model) finds them.
from lever.core import CapabilityError, Model, wrap
from lever.evaluate import (
    ZeroShotHead,
    bootstrap_ci,
    clip_scorer,
    counterfactual_eval,
    logit_diff,
    restored_fraction,
    vlm_scorer,
)
from lever.intervene import ablate, blend, diff_of_means, mean_activations, patch_sweep, steer, task_vector
from lever.models import chat_inputs, load, pixels
from lever.read import (
    decompose_image_embedding,
    image_features,
    joint_lens,
    linear_cka,
    logit_lens,
    top_tokens,
    weight_diff,
)
from lever.results import Provenance, Result

__all__ = [
    "Model", "wrap", "load", "chat_inputs", "pixels", "CapabilityError",
    "logit_lens", "top_tokens", "joint_lens", "decompose_image_embedding", "image_features", "linear_cka",
    "weight_diff", "patch_sweep", "ablate", "mean_activations", "steer", "diff_of_means", "blend", "task_vector",
    "ZeroShotHead", "logit_diff", "restored_fraction", "bootstrap_ci",
    "counterfactual_eval", "vlm_scorer", "clip_scorer",
    "Result", "Provenance",
]
