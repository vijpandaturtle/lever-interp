"""Weight editing: change parameters temporarily and see what the model does.

Same contract as `Model.patch`: a context manager that restores every edited parameter on exit,
even if the experiment inside fails, so a model is never left silently modified.

  - `blend(m, other, alpha)`: interpolate m's weights toward another checkpoint of the same
    architecture. Sweeping alpha between a base and its fine-tune, per component, asks *which*
    changed components carry a behaviour (e.g. "stops for red lights").
  - `task_vector(m, base, tuned, scale)`: add scale * (tuned - base). scale=-1 on the fine-tune
    removes the fine-tune's change; scale>1 extrapolates it.
  - `edit_parameters(m, fn)`: the general form both are built on.

Components are names from `Model.components()` ("lm.blocks.3.mlp"), with shell-style patterns
("lm.blocks.*.attn"); omitted means every parameter.

Caveats:
  - Originals are backed up on CPU, so editing everything costs one CPU copy of those weights.
  - Tied parameters (e.g. lm_head tied to embed_tokens) are one tensor: editing one edits both.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from fnmatch import fnmatchcase

import torch

from lever.core import Model


def parameters_of(m: Model, components: Iterable[str] | None = None) -> list[str]:
    """Parameter names covered by these component names/patterns (every parameter if None)."""
    comps = m.components()
    if components is None:
        return [n for names in comps.values() for n in names]
    out = []
    for pat in components:
        hits = [c for c in comps if fnmatchcase(c, pat)]
        if not hits:
            raise KeyError(f"no component matches {pat!r}; see Model.components()")
        for c in hits:
            out += [n for n in comps[c] if n not in out]
    return out


@contextmanager
def edit_parameters(m: Model, fn: Callable[[str, torch.Tensor], torch.Tensor | None],
                    names: Iterable[str] | None = None) -> Iterator[None]:
    """Set each named parameter to `fn(name, current)` (None leaves it alone) inside the block."""
    params = dict(m.model.named_parameters())
    names = list(names) if names is not None else list(params)
    backup: dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for n in names:
                p = params[n]
                new = fn(n, p.detach())
                if new is None:
                    continue
                if new.shape != p.shape:
                    raise ValueError(f"edit of {n} has shape {tuple(new.shape)}, expected {tuple(p.shape)}")
                backup[n] = p.detach().cpu().clone()
                p.copy_(new.to(p.device, p.dtype))
        yield
    finally:
        with torch.no_grad():
            for n, old in backup.items():
                params[n].copy_(old.to(params[n].device))


def _same_arch(*models: Model) -> None:
    shapes = [{n: p.shape for n, p in x.model.named_parameters()} for x in models]
    if any(s != shapes[0] for s in shapes[1:]):
        raise ValueError("models must share an architecture (same parameter names and shapes)")


@contextmanager
def blend(m: Model, other: Model, alpha: float, components: Iterable[str] | None = None) -> Iterator[None]:
    """Weights become (1 - alpha) * m + alpha * other for the chosen components."""
    _same_arch(m, other)
    op = dict(other.model.named_parameters())

    def fn(n, p):
        return torch.lerp(p.float(), op[n].detach().to(p.device).float(), alpha)

    with edit_parameters(m, fn, parameters_of(m, components)):
        yield


@contextmanager
def task_vector(m: Model, base: Model, tuned: Model, scale: float = 1.0,
                components: Iterable[str] | None = None) -> Iterator[None]:
    """Weights become m + scale * (tuned - base) for the chosen components."""
    _same_arch(m, base, tuned)
    bp, tp = dict(base.model.named_parameters()), dict(tuned.model.named_parameters())

    def fn(n, p):
        delta = tp[n].detach().to(p.device).float() - bp[n].detach().to(p.device).float()
        return p.float() + scale * delta

    with edit_parameters(m, fn, parameters_of(m, components)):
        yield
