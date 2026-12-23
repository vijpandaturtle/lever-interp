"""Exact direct-effect decomposition of a CLIP image embedding into per-head and per-MLP parts
(Gandelsman et al. 2023).

Turns "which parts of the ViT produce this prediction?" from an ablation search into one forward
pass. Any component's direct effect on any label is just `component @ text_emb`: the basis for
finding label-specific heads and text-reading heads for typographic attacks.

Caveat: direct effect only. A head that matters by feeding later layers shows up small here;
confirm with `Model.patch` (lever.intervene). CLIP only for now: SigLIP's attention-pooling head
isn't linear in the residual stream, so the same algebra doesn't apply.
"""

from __future__ import annotations

import torch

from lever.core import CapabilityError, Model


@torch.no_grad()
def decompose_image_embedding(m: Model, pixel_values: torch.Tensor) -> tuple[torch.Tensor, list[str]]:
    """components [b, n_components, d_joint] and their names, with
    components.sum(1) == vision.out(pooled CLS) exactly (the un-normalized image embedding).

    CLS residual after the last block = embed + sum_i (attn_i + mlp_i), and attn_i = sum_h head_h +
    bias. Freezing the final LayerNorm's per-sample mean/std (a standard, exact-for-this-input
    linearization), each part maps linearly to the joint space.
    """
    if m.model_type != "clip":
        raise CapabilityError(f"decompose_image_embedding is CLIP-only, got {m.model_type!r}")
    m.require("per_head")
    n_layers = m.n_layers("vision")
    with m.record(["vision.embed", "vision.blocks.*.attn.z", "vision.blocks.*.mlp.out"]) as cache:
        m.model.vision_model(pixel_values=pixel_values.to(m.device))

    parts, names = [cache["vision.embed"][:, 0]], ["embed"]
    for i in range(n_layers):
        out_proj = m.module(f"vision.blocks.{i}.attn.out").out_proj
        z = cache[f"vision.blocks.{i}.attn.z"][:, 0]  # [b, heads, d_head]
        w = out_proj.weight.unflatten(1, z.shape[-2:])  # [d, heads, d_head]
        for h in range(z.shape[-2]):
            parts.append(z[:, h] @ w[:, h].T)
            names.append(f"L{i}.H{h}")
        parts.append(out_proj.bias.expand_as(parts[-1]) if out_proj.bias is not None else torch.zeros_like(parts[-1]))
        names.append(f"L{i}.attn_bias")
        parts.append(cache[f"vision.blocks.{i}.mlp.out"][:, 0])
        names.append(f"L{i}.mlp")

    comps = torch.stack(parts, 1)  # [b, n, d_vis]
    x = comps.sum(1)
    ln = m.module("vision.final_norm")
    std = (x.var(-1, unbiased=False, keepdim=True) + ln.eps).sqrt()
    normed = (comps - comps.mean(-1, keepdim=True)) / std.unsqueeze(1) * ln.weight
    comps = torch.cat([normed, ln.bias.expand(x.shape[0], 1, -1)], 1)
    names.append("ln_bias")
    return m.module("vision.out")(comps), names
