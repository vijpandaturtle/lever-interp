"""LLaVA adapter: the simplest VLM bridge, a CLIP or SigLIP ViT + a 2-layer MLP projector + an LM.

Towers:
    vision      the ViT (CLIP in llava-1.5, SigLIP in llava-interleave); n_prefix=1 for CLIP's CLS
    projector   projector.out = image features in LM space, one row per image token
    lm          the decoder (see `_decoder` for `lm.embed`'s caveat)

Caveats:
  - LLaVA reads vision features from `vision_feature_layer` (default -2), not the last block, and
    drops CLS by default. Patching vision blocks after that layer changes nothing; that's expected.
  - `vision.final_norm` is left out on purpose: the ViT's post-LayerNorm runs but LLaVA never
    uses its output, so a hook there would look meaningful and measure nothing.
  - anyres/tiled checkpoints (llava-next) aren't model_type "llava" and aren't covered.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch

from lever.core import TowerSpec, register
from lever.models._decoder import DecoderVLMAdapter


@register
class LlavaAdapter(DecoderVLMAdapter):
    model_types = ("llava",)

    def towers(self) -> dict[str, TowerSpec]:
        tower = self.model.model.vision_tower
        # The tower is sometimes the bare transformer and sometimes a *Model wrapping one
        # (SigLIP in llava-interleave); both expose the same layout one level apart.
        root = "model.vision_tower" + (".vision_model" if hasattr(tower, "vision_model") else "")
        vc = self.model.config.vision_config
        is_clip = vc.model_type.startswith("clip")
        return {
            "vision": TowerSpec(blocks=f"{root}.encoder.layers", attn="self_attn", o_proj="self_attn.out_proj",
                                mlp="mlp", n_heads=vc.num_attention_heads, q_proj="self_attn.q_proj",
                                k_proj="self_attn.k_proj", v_proj="self_attn.v_proj",
                                embed=f"{root}.pre_layrnorm" if is_clip else f"{root}.embeddings",
                                n_prefix=1 if is_clip else 0),
            "projector": TowerSpec(out="model.multi_modal_projector"),
            "lm": self.lm_tower(),
        }

    def image_grid(self, inputs: Mapping[str, torch.Tensor]) -> tuple[int, int]:
        # LLaVA only implies the grid through the token count.
        n = int(self.modality_masks(inputs)["image"][0].sum())
        side = math.isqrt(n)
        if side * side != n:
            raise ValueError(f"{n} image tokens is not a square grid (anyres/tiling needs custom handling)")
        return side, side
