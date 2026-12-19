"""Steering: add a direction to the residual stream and see how behaviour moves.

The direction usually comes from contrasting two sets of inputs (`diff_of_means`: e.g. scenes
with vs without a pedestrian, or a stamped vs blank label), which is also a cheap test of whether a
linearly-readable concept is causally used: reading a direction and steering with it are
different claims.

Caveats:
  - The scale that matters depends on the residual norm at that layer; sweep `scale` rather than
    trusting one value, and compare against a random direction of the same norm.
  - `positions` is [batch, tokens]; with a KV cache during generation, later steps see one token
    at a time, so either steer without positions or only the prefill pass.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch

from lever.core import Model


def diff_of_means(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """mean(a) - mean(b) over every dim but the last: [..., d] x [..., d] -> [d]."""
    return a.reshape(-1, a.shape[-1]).float().mean(0) - b.reshape(-1, b.shape[-1]).float().mean(0)


@contextmanager
def steer(m: Model, name: str, vector: torch.Tensor, *, scale: float = 1.0,
          positions: torch.Tensor | None = None) -> Iterator[None]:
    """Add `scale * vector` [d] to the activation at `name` (patterns allowed), at every position
    or only where `positions` [batch, tokens] is True."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        v = (scale * vector).to(x.device, x.dtype)
        if v.shape[-1] != x.shape[-1]:
            raise ValueError(f"vector has width {v.shape[-1]}, {name} has {x.shape[-1]}")
        if positions is None:
            return x + v
        p = positions.to(x.device)
        if p.shape != x.shape[: p.dim()]:
            raise ValueError(f"positions {tuple(p.shape)} don't match {name} {tuple(x.shape)}")
        return x + p.reshape(*p.shape, *([1] * (x.dim() - p.dim()))).to(x.dtype) * v

    with m.patch({name: fn}):
        yield
