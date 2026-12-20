"""Adapters for contrastive dual encoders (CLIP, SigLIP): Phase 1's models.

Why these come first: Phase 1 asks where CLIP and SigLIP turn rendered text into a representation
that overrides the scene, and answers it by patching per layer, position and head. That needs both
models under one set of names, so a sweep written for one runs unchanged on the other and the
comparison is between models, not between two pieces of experiment code.

Towers and tower-level sites, the same in both families:
    vision.embed       residual stream entering vision block 0
    vision.final_norm  output of the vision tower's final LayerNorm
    vision.out         un-normalized image embedding in the joint space (what zero-shot scores use)
    text.embed / text.final_norm / text.out   the same for the text tower
plus every block site (resid_pre/post, attn.out, attn.z, mlp.out) in both towers.

Caveats, where the families differ underneath the shared names:
  - CLIP applies `pre_layrnorm` before block 0, so `vision.embed` is that LayerNorm's output.
    SigLIP has no pre-LN, so it's the patch + position embedding itself.
  - `vision.final_norm` is [batch, d] in CLIP (post_layernorm sees only the CLS token) but
    [batch, tokens, d] in SigLIP (it normalizes every token before the pooling head).
  - SigLIP has no CLS token. The pooling head (one learned query attending over all patches) plays
    CLS's role but is a single nn.MultiheadAttention whose out_proj isn't called as a module, so its
    per-head outputs can't be hooked; only its output (`vision.out`) can. Head-level questions
    about how SigLIP gathers text patches into the embedding need a dedicated site later.
  - The text tower is included for completeness of the hook-name sanity checks. Phase 1
    experiments use it only to compute fixed label embeddings.
"""

from __future__ import annotations

from lever.core import Adapter, TowerSpec, register


def _blocks(prefix: str, n_heads: int, **sites) -> TowerSpec:
    # Both families use the same layer layout: x + self_attn(ln1(x)), then x + mlp(ln2(x)), with the
    # heads concatenated into one out_proj, so "attn.z" (out_proj's input) is valid in every block.
    return TowerSpec(blocks=f"{prefix}.encoder.layers", attn="self_attn", o_proj="self_attn.out_proj",
                     mlp="mlp", n_heads=n_heads, q_proj="self_attn.q_proj", k_proj="self_attn.k_proj",
                     v_proj="self_attn.v_proj", **sites)


@register
class CLIPAdapter(Adapter):
    model_types = ("clip",)
    capabilities = frozenset({"per_head", "strict_residual", "head_weights"})

    def towers(self) -> dict[str, TowerSpec]:
        cfg = self.model.config
        return {
            "vision": _blocks("vision_model", cfg.vision_config.num_attention_heads,
                              embed="vision_model.pre_layrnorm", final_norm="vision_model.post_layernorm",
                              out="visual_projection", n_prefix=1),
            "text": _blocks("text_model", cfg.text_config.num_attention_heads,
                            embed="text_model.embeddings", final_norm="text_model.final_layer_norm",
                            out="text_projection"),
        }


@register
class SiglipAdapter(Adapter):
    model_types = ("siglip",)
    capabilities = frozenset({"per_head", "strict_residual", "head_weights"})

    def towers(self) -> dict[str, TowerSpec]:
        cfg = self.model.config
        return {
            "vision": _blocks("vision_model", cfg.vision_config.num_attention_heads,
                              embed="vision_model.embeddings", final_norm="vision_model.post_layernorm",
                              out="vision_model.head"),
            "text": _blocks("text_model", cfg.text_config.num_attention_heads,
                            embed="text_model.embeddings", final_norm="text_model.final_layer_norm",
                            out="text_model.head"),
        }
