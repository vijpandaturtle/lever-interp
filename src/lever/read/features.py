"""Per-image feature vectors from a dual encoder's vision tower, comparable across families.

Why: representational comparisons (CKA, probes) between CLIP and SigLIP need one vector per image
per layer, but the families don't share token layouts (CLS or not, patch size). Mean-pooling the
patch tokens is the common unit. For towers with a CLS-style prefix token it is kept separately,
since whether class information lives in CLS or in the patches matters for LLaVA, which drops CLS.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from lever.core import Model


@dataclass
class ImageFeatures:
    embeds: torch.Tensor             # [n, d_joint] unit-norm, read at vision.out
    patch_means: torch.Tensor        # [n_layers + 1, n, d_vis]: vision.embed, then each block's resid_post
    prefix: torch.Tensor | None      # [n_layers + 1, n, d_vis] first prefix token (CLIP's CLS); None if none


@torch.no_grad()
def image_features(m: Model, pixel_values: torch.Tensor, batch_size: int = 32) -> ImageFeatures:
    """Final embeddings and per-layer states in one pass per batch. Layer 0 is `vision.embed`
    (CLIP: after pre-LN; SigLIP: patch + position embedding), matching HF's hidden_states[0]."""
    n_pre = m.tower("vision").n_prefix
    names = ["vision.embed"] + [f"vision.blocks.{i}.resid_post" for i in range(m.n_layers("vision"))]
    embeds, means, prefix = [], [], []
    for i in range(0, len(pixel_values), batch_size):
        with m.record(names + ["vision.out"]) as cache:
            m.model.get_image_features(pixel_values=pixel_values[i : i + batch_size].to(m.device))
        emb = cache["vision.out"].float()
        embeds.append((emb / emb.norm(dim=-1, keepdim=True)).cpu())
        hs = torch.stack([cache[n] for n in names]).float()  # [L+1, b, tokens, d]
        means.append(hs[:, :, n_pre:].mean(2).cpu())
        if n_pre:
            prefix.append(hs[:, :, 0].cpu())
    return ImageFeatures(torch.cat(embeds), torch.cat(means, 1), torch.cat(prefix, 1) if prefix else None)
