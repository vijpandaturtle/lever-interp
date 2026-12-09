"""Interpretability tooling for CLIP, LLaVA, and Qwen-VL-family models."""

# Imported for its side effect: registers every adapter, so lever.wrap(model) finds them.
import lever.adapters  # noqa: F401
from lever.clip import CLIP, decompose_image_embedding, label_probs, load_clip
from lever.core import Model, wrap
from lever.counterfactual import CounterfactualEval, clip_scorer, counterfactual_eval, vlm_scorer
from lever.hooks import patch_output, record
from lever.lens import logit_lens, top_tokens
from lever.models import VLM, load_vlm, wrap_model

__all__ = [
    "Model", "wrap",
    "CLIP", "load_clip", "decompose_image_embedding", "label_probs",
    "VLM", "load_vlm", "wrap_model",
    "record", "patch_output", "logit_lens", "top_tokens",
    "counterfactual_eval", "CounterfactualEval", "vlm_scorer", "clip_scorer",
]
