"""Evaluation: readouts that turn activations into answer scores, behavioural counterfactuals,
and the metrics/statistics every technique reports with."""

from lever.evaluate.counterfactual import Condition, CounterfactualEval, clip_scorer, counterfactual_eval, vlm_scorer
from lever.evaluate.metrics import Restored, bootstrap_ci, logit_diff, restored_fraction
from lever.evaluate.readouts import DEFAULT_TEMPLATES, ZeroShotHead, encode_text, text_padding

__all__ = [
    "ZeroShotHead", "encode_text", "text_padding", "DEFAULT_TEMPLATES",
    "logit_diff", "restored_fraction", "Restored", "bootstrap_ci",
    "counterfactual_eval", "CounterfactualEval", "Condition", "vlm_scorer", "clip_scorer",
]
