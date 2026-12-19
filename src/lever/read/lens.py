"""Lenses: decode an intermediate state as if the model stopped there.

`logit_lens` (LM side of a VLM): the cheapest first look at what a state "means". Especially useful
at *image-token* positions, which have no next-token target, so it's the only direct way to ask
"does this patch's representation look like the word 'car' yet?" Biased toward late layers (early
states aren't in the unembedding's basis); a tuned lens is the fix if the plain one is too noisy.

`joint_lens` (CLIP's vision tower): the same idea for a dual encoder, whose readout is the joint
image-text space rather than a vocabulary.
"""

from __future__ import annotations

import torch

from lever.core import CapabilityError, Model


@torch.no_grad()
def logit_lens(m: Model, resid: torch.Tensor) -> torch.Tensor:
    """resid [..., d_model] -> log-probs [..., vocab], through the model's own final norm + lm_head.

    Applied to the last block's output it exactly reproduces the model's logits (tested), which is
    the check that the adapter picked the right norm.
    """
    m.require("unembed")
    return m.adapter.unembed(resid).float().log_softmax(-1)


def top_tokens(m: Model, logprobs: torch.Tensor, k: int = 5) -> list[list[tuple[str, float]]]:
    """logprobs [n, vocab] -> per-row [(token_str, prob)]. For printing and JSON dumps: the point of
    a lens is being human-readable. Falls back to ids when no tokenizer is attached."""
    tok = getattr(m.processor, "tokenizer", m.processor)
    decode = (lambda i: tok.decode([int(i)])) if tok is not None else (lambda i: str(int(i)))
    vals, idx = logprobs.topk(k, dim=-1)
    return [[(decode(i), p) for i, p in zip(row_i, row_v.exp().tolist())] for row_i, row_v in zip(idx, vals)]


@torch.no_grad()
def joint_lens(m: Model, resid: torch.Tensor) -> torch.Tensor:
    """Map a CLIP vision residual (any layer, any token) into the joint space as if it were the
    final CLS state: vision.final_norm -> vision.out -> unit-normalize.

    Tells you at which depth the image "already means" a label. On the final CLS it equals the
    image embedding (tested). On patch tokens it's off-distribution (they're never projected in
    training), so treat patch maps as suggestive. CLIP only: SigLIP's readout is an attention-
    pooling head over all tokens, not a per-token map.
    """
    if m.model_type != "clip":
        raise CapabilityError(f"joint_lens needs a per-token readout; {m.model_type!r} has none")
    out = m.module("vision.out")
    x = resid.to(out.weight.device, dtype=out.weight.dtype)
    emb = out(m.module("vision.final_norm")(x))
    return emb / emb.norm(dim=-1, keepdim=True)
