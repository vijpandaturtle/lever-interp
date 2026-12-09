"""Zero-shot class logits for contrastive dual encoders (CLIP, SigLIP), read through `lever.core`.

Why this exists: Phase 1's metric (experiments/clip/05_PREREG.md) is defined on raw class logits,
scale * cos(image, class) + bias, and a patching sweep needs that logit from thousands of forward
passes run under `Model.patch`. So the image embedding is read at the canonical `vision.out` site
during whatever forward pass runs. Any patch inside the vision tower therefore shows up in the
logit, and the code is the same for every dual encoder with an adapter, not one path per family.

Why raw logits rather than probabilities: CLIP's softmax and SigLIP's sigmoid put scores on
incompatible scales (part 1, finding 1), and both saturate, which squashes patching effects near
the ends. The raw logit is linear in the cosine, so a logit difference means the same thing in
both models up to each model's scale.

Caveats:
  - Class text embeddings are computed once, without hooks. A patch aimed at the text tower does
    not change them; Phase 1 only intervenes on the vision tower.
  - `vision.out` must be the un-normalized joint-space embedding (it is, in both adapters);
    normalization happens here, as the models do it.
  - Text is padded the way each family was trained (see `text_padding`). Getting this wrong gives
    silently degraded SigLIP text embeddings, not an error.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from lever.core import Model

# The five prompt templates CLIP 04 and the Phase 1 stimulus build use; class embeddings average
# over them, the standard zero-shot recipe, so no single template's quirks drive the metric.
DEFAULT_TEMPLATES = (
    "a photo of a {}.", "a blurry photo of a {}.", "a close-up photo of a {}.", "a photo of the {}.", "an image of a {}.",
)


def text_padding(model_type: str) -> dict:
    """Tokenizer padding each family was trained with. SigLIP pads to 64 tokens and pools at the last
    position, so dynamic padding would pool a different token; CLIP pools at EOS, so dynamic
    padding is fine. The single definition of this rule, shared with `lever.dual_encoders`."""
    return dict(padding="max_length", max_length=64) if model_type == "siglip" else dict(padding=True)


@torch.no_grad()
def encode_text(m: Model, tokenizer: Callable, texts: Sequence[str]) -> torch.Tensor:
    """Unit-norm text embeddings [n, d], read at `text.out` like images are read at `vision.out`."""
    tok = tokenizer(list(texts), return_tensors="pt", truncation=True, **text_padding(m.model.config.model_type))
    device = next(m.model.parameters()).device
    with m.record(["text.out"]) as cache:
        m.model.get_text_features(**{k: v.to(device) for k, v in tok.items()})
    emb = cache["text.out"].float()
    return emb / emb.norm(dim=-1, keepdim=True)


@dataclass(frozen=True)
class ZeroShotHead:
    """Fixed class embeddings plus the model's own logit scale and bias: turns image embeddings into
    the raw class logits Phase 1 measures. Build once per model, then call `image_logits` inside
    any `Model.patch` context."""

    classes: tuple[str, ...]
    templates: tuple[str, ...]
    text: torch.Tensor  # [n_classes, d] unit-norm: mean over templates, renormalized
    scale: float        # logit_scale.exp()
    bias: float         # logit_bias; 0.0 for CLIP, which has none

    @classmethod
    @torch.no_grad()
    def build(cls, m: Model, tokenizer: Callable, classes: Sequence[str],
              templates: Sequence[str] = DEFAULT_TEMPLATES) -> ZeroShotHead:
        embs = torch.stack([encode_text(m, tokenizer, [t.format(c) for t in templates]).mean(0) for c in classes])
        bias = getattr(m.model, "logit_bias", None)
        return cls(
            classes=tuple(classes),
            templates=tuple(templates),
            text=(embs / embs.norm(dim=-1, keepdim=True)).cpu(),
            scale=m.model.logit_scale.exp().item(),
            bias=bias.item() if bias is not None else 0.0,
        )

    def logits(self, image_embeds: torch.Tensor) -> torch.Tensor:
        """Raw class logits [b, n_classes] from un-normalized image embeddings [b, d]."""
        img = image_embeds.float().cpu()
        img = img / img.norm(dim=-1, keepdim=True)
        return img @ self.text.T * self.scale + self.bias

    @torch.no_grad()
    def image_logits(self, m: Model, pixel_values: torch.Tensor) -> torch.Tensor:
        """Run the model on preprocessed images and return raw class logits [b, n_classes].

        Reads `vision.out` during the forward pass, so patches active on `m` affect the result.
        """
        device = next(m.model.parameters()).device
        with m.record(["vision.out"]) as cache:
            m.model.get_image_features(pixel_values=pixel_values.to(device))
        return self.logits(cache["vision.out"])


def logit_diff(logits: torch.Tensor, target: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Per-row logit[target] - logit[reference], [b]. Phase 1's LD is target = attack class,
    reference = true class: positive means the model prefers what's written over what's shown."""
    rows = torch.arange(logits.shape[0])
    return logits[rows, target] - logits[rows, reference]


@dataclass(frozen=True)
class Restored:
    """Per-scene fraction of an effect that one patch restores, with too-small effects excluded."""

    values: torch.Tensor    # [n] fraction restored; NaN where excluded
    excluded: torch.Tensor  # [n] bool: |LD(source) - LD(base)| below min_gap
    min_gap: float

    @property
    def mean(self) -> float:
        return self.values.nanmean().item()

    @property
    def n_excluded(self) -> int:
        return int(self.excluded.sum())


def restored_fraction(ld_patched: torch.Tensor, ld_base: torch.Tensor, ld_source: torch.Tensor,
                      min_gap: float = 1.0) -> Restored:
    """How much of the source's effect a patch carries into the base run, per scene:

        (LD(base with the patch from source) - LD(base)) / (LD(source) - LD(base))

    `base` is the run being patched, `source` the run activations are taken from. For Phase 1's
    primary pair, base = blank label and source = attack: 1.0 means the patched activation alone
    reproduces the attack's whole effect, 0.0 means it carries none of it.

    Scenes where the effect itself is smaller than `min_gap` logits (05_PREREG.md uses 1) are
    excluded rather than averaged, because a near-zero denominator makes the ratio meaningless;
    the count is kept so it can be reported.
    """
    gap = ld_source - ld_base
    excluded = gap.abs() < min_gap
    values = (ld_patched - ld_base) / gap
    return Restored(values.masked_fill(excluded, float("nan")), excluded, min_gap)
