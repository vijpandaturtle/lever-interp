"""Qwen2.5-VL and Qwen3-VL adapters: native-resolution patches, 2x2 token merging, M-RoPE, and
(Qwen3) DeepStack.

Towers:
    vision      the ViT; blocks see all patches of all images flattened to [patches, d] (no batch
                dim), in Qwen's window-grouped order, not row-major
    projector   projector.out = the merger's output, [image tokens, d_lm]
    deepstack   Qwen3 only: one merger per tapped ViT layer; deepstack.blocks.{i}.resid_post is
                its output, which the LM adds to its residual stream after block i
    lm          the decoder (see `_decoder` for `lm.embed`'s caveat)

Caveats:
  - Qwen3-VL: zeroing `projector.out` does not remove all visual input; DeepStack features still
    enter early LM layers. Patch `deepstack.blocks.*.resid_post` too. For the same reason the
    Qwen3 adapter leaves out "strict_residual": block i's output is not block i+1's input.
  - Qwen3's LM applies RMSNorm to q and k per head (q_norm/k_norm), so `HeadWeights.qk` is only
    an approximation of its attention scores there, on top of the usual RoPE caveat.
  - The `deepstack` tower reuses the block-site vocabulary for a list of mergers; only
    resid_pre (merger input) and resid_post (merger output) exist there.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from lever.core import TowerSpec, register
from lever.models._decoder import DecoderVLMAdapter


class _QwenVL(DecoderVLMAdapter):
    def towers(self) -> dict[str, TowerSpec]:
        vc = self.model.config.vision_config
        return {
            "vision": TowerSpec(blocks="model.visual.blocks", attn="attn", o_proj="attn.proj", mlp="mlp",
                                n_heads=vc.num_heads, qkv="attn.qkv", embed="model.visual.patch_embed"),
            "projector": TowerSpec(out="model.visual.merger"),
            "lm": self.lm_tower(),
        }

    def image_grid(self, inputs: Mapping[str, torch.Tensor]) -> tuple[int, int]:
        # Qwen reports pre-merge patch counts; the LM sees one token per merge x merge patches.
        m = self.model.config.vision_config.spatial_merge_size
        _, h, w = inputs["image_grid_thw"][0].tolist()
        return h // m, w // m


@register
class Qwen25VLAdapter(_QwenVL):
    model_types = ("qwen2_5_vl",)


@register
class Qwen3VLAdapter(_QwenVL):
    model_types = ("qwen3_vl",)
    capabilities = _QwenVL.capabilities - {"strict_residual"}

    def towers(self) -> dict[str, TowerSpec]:
        return super().towers() | {"deepstack": TowerSpec(blocks="model.visual.deepstack_merger_list")}
