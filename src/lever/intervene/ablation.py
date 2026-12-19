"""Ablation: remove what an activation carries and see what the model does without it.

Zero ablation is the bluntest version and pushes activations off-distribution; mean ablation
(replace with the activation's average over a reference set) keeps the scale the next layer
expects and is usually the better default. Both are one `Model.patch` with a mask, so they can be
restricted to some heads of a per-head site, or to some token positions.

Caveats:
  - Effects are total, not direct: everything downstream recomputes.
  - `positions` masks are [batch, tokens] and need the patched batch to have that shape; with a KV
    cache during generation, later steps see one token at a time, so restrict to the prefill pass.
  - Qwen vision blocks have no batch dim ([patches, d]); pass `positions` as [1, patches] there.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from lever.core import Model


@torch.no_grad()
def mean_activations(m: Model, names: Sequence[str], batches: Iterable[Any], forward: Callable[[Any], Any],
                     over_tokens: bool = False) -> dict[str, torch.Tensor]:
    """Average activation at each concrete hook point over a reference set, for `ablate(mean=...)`.

    `forward(batch)` must run the model on one batch. Averages over the batch dim, keeping one
    mean per token position; with `over_tokens` also over positions (needed when sequence lengths
    differ between batches, as they do for VLM prompts).
    """
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    for batch in batches:
        with m.record(list(names), to_cpu=True) as cache:
            forward(batch)
        for k, v in cache.items():
            v = v.flatten(0, 1) if over_tokens and v.dim() > 2 else v
            sums[k] = sums.get(k, 0) + v.double().sum(0)
            counts[k] = counts.get(k, 0) + v.shape[0]
    if not counts:
        raise ValueError("no batches")
    return {k: (v / counts[k]).float() for k, v in sums.items()}


@contextmanager
def ablate(m: Model, names: Sequence[str], *, mean: Mapping[str, torch.Tensor] | None = None,
           heads: Sequence[int] | None = None, positions: torch.Tensor | None = None) -> Iterator[None]:
    """Replace activations at `names` (patterns allowed) with zero, or with `mean[name]` from
    `mean_activations`, inside the block.

    `heads`: only these heads (per-head sites like "lm.blocks.3.attn.z"). `positions`: bool
    [batch, tokens], only these positions. Both together ablate those heads at those positions.
    """
    points = [hp for n in names for hp in m.resolve(n)]
    if heads is not None and any(hp.n_heads is None for hp in points):
        raise ValueError("`heads` needs per-head sites (attn.z)")
    if mean is not None:
        missing = [hp.name for hp in points if hp.name not in mean]
        if missing:
            raise KeyError(f"no mean for {missing}; compute it with mean_activations over the same names")

    def make(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        def fn(x: torch.Tensor) -> torch.Tensor:
            target = mean[name].to(x.device, x.dtype) if mean is not None else torch.zeros((), dtype=x.dtype, device=x.device)
            keep = torch.ones((), dtype=torch.bool, device=x.device)
            if heads is not None:
                h = torch.zeros(x.shape[-2], dtype=torch.bool, device=x.device)
                h[list(heads)] = True
                keep = keep & h[:, None]
            if positions is not None:
                p = positions.to(x.device)
                if p.shape != x.shape[: p.dim()]:
                    raise ValueError(f"positions {tuple(p.shape)} don't match {name} {tuple(x.shape)}")
                keep = keep & p.reshape(*p.shape, *([1] * (x.dim() - p.dim())))
            return torch.where(keep, target, x)
        return fn

    with m.patch({hp.name: make(hp.name) for hp in points}):
        yield
