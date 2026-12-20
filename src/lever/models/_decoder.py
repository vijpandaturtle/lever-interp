"""Shared adapter base for decoder VLMs: vision tower -> projector -> decoder LM, with image
features spliced into the token sequence at `image_token_id` positions (LLaVA, Qwen-VL).

What every such model shares, and so lives here once:
  - the lm tower: `model.language_model` blocks, `embed_tokens`, final `norm`, and `lm_head`
  - `unembed`: final norm then lm_head, the readout the logit lens needs
  - `modality_masks`: image positions are where `input_ids == image_token_id`

Caveat on `lm.embed`: it is the token-embedding output, taken *before* image features are spliced
in, so image positions there hold the placeholder token's embedding. The LM's real input is
`lm.blocks.0.resid_pre`.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from lever.core import Adapter, TowerSpec


class DecoderVLMAdapter(Adapter):
    capabilities = frozenset({"per_head", "strict_residual", "unembed", "modality_positions", "head_weights"})

    def lm_tower(self) -> TowerSpec:
        tc = self.model.config.text_config
        return TowerSpec(blocks="model.language_model.layers", attn="self_attn", o_proj="self_attn.o_proj",
                         mlp="mlp", n_heads=tc.num_attention_heads,
                         q_proj="self_attn.q_proj", k_proj="self_attn.k_proj", v_proj="self_attn.v_proj",
                         n_kv_heads=getattr(tc, "num_key_value_heads", None) or tc.num_attention_heads,
                         embed="model.language_model.embed_tokens", final_norm="model.language_model.norm")

    def unembed(self, resid: torch.Tensor) -> torch.Tensor:
        head = self.model.lm_head
        # Cast to the head's device/dtype so CPU/fp32 caches (record(to_cpu=True)) can be fed back in.
        x = resid.to(head.weight.device, dtype=head.weight.dtype)
        return head(self.model.model.language_model.norm(x))

    def modality_masks(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        ids = inputs["input_ids"]
        image = ids == self.model.config.image_token_id
        return {"image": image, "text": ~image}
