"""Weight-space reading: what does a model's weights say, independent of any input?

Two uses, both data-free and so cheap enough to run before any activation experiment:
  - Diffing a fine-tune against its base (`weight_diff`): which components changed, and by how
    much relative to their size? For a driving fine-tune of Qwen-VL this is the first map of where
    to look; activation patching then tests whether those changes matter.
  - Per-head circuits (`Model.head_weights`, `HeadWeights.ov` / `.qk`): what a head can move and
    what it attends on, for any input.

Caveats:
  - Norms ignore function: a large change in a component the model barely uses can matter less
    than a small one in a bottleneck. Treat the ranking as a search prior, then confirm causally.
  - Norms are not folded: a LayerNorm/RMSNorm scale in front of a matrix rescales its effective
    weights, and fine-tuning can move either. `rest` (the block's norms) is reported separately.
  - Under grouped-query attention a k/v head is shared by several query heads, so a change to it
    shows up in each of their per-head diffs (`shared_kv=True` marks those rows).
  - QK ignores rotary position embeddings, and Qwen3's per-head q/k norms.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from lever.core import Model


@dataclass(frozen=True)
class ComponentDiff:
    name: str            # a Model.components() key, e.g. "lm.blocks.3.mlp"
    delta_norm: float    # ||tuned - base||_F over the component's parameters
    base_norm: float     # ||base||_F
    n_params: int

    @property
    def relative(self) -> float:
        return self.delta_norm / self.base_norm if self.base_norm else float("inf") if self.delta_norm else 0.0


@dataclass(frozen=True)
class HeadDiff:
    name: str                    # "{tower}.blocks.{i}.attn.head.{h}"
    delta_norm: float            # over W_Q, W_K, W_V, W_O of this head
    base_norm: float
    per_matrix: dict[str, float]  # delta norm of each of Q, K, V, O
    shared_kv: bool              # K/V are shared with other query heads (GQA)

    @property
    def relative(self) -> float:
        return self.delta_norm / self.base_norm if self.base_norm else 0.0


@dataclass
class WeightDiff:
    components: list[ComponentDiff]
    heads: list[HeadDiff] = field(default_factory=list)

    @property
    def delta_norm(self) -> float:
        return sum(c.delta_norm**2 for c in self.components) ** 0.5

    def ranked(self, by: str = "relative", heads: bool = False, k: int | None = None):
        """Components (or heads) sorted by `relative` or `delta_norm`, largest first."""
        rows = self.heads if heads else self.components
        return sorted(rows, key=lambda r: getattr(r, by), reverse=True)[:k]

    def table(self, heads: bool = False) -> list[dict]:
        """JSON-safe rows, for a `Result`'s data."""
        rows = self.heads if heads else self.components
        return [{"name": r.name, "delta_norm": r.delta_norm, "base_norm": r.base_norm, "relative": r.relative}
                for r in rows]


def _check_compatible(base: Model, tuned: Model) -> None:
    if base.model_type != tuned.model_type:
        raise ValueError(f"different architectures: {base.model_type!r} vs {tuned.model_type!r}")
    bp, tp = dict(base.model.named_parameters()), dict(tuned.model.named_parameters())
    if bp.keys() != tp.keys():
        raise ValueError(f"parameter names differ: {sorted(bp.keys() ^ tp.keys())[:5]} ...")
    bad = [n for n in bp if bp[n].shape != tp[n].shape]
    if bad:
        raise ValueError(f"shapes differ for {bad[:5]}")


@torch.no_grad()
def weight_diff(base: Model, tuned: Model, heads: bool = True) -> WeightDiff:
    """Per-component (and, where the adapter supports it, per-head) size of tuned - base.

    Components are `base.components()`: disjoint and complete, so `WeightDiff.delta_norm` is the
    whole model's change. Works one parameter at a time on CPU, so two large checkpoints never
    need a second full copy in memory beyond what's already loaded.
    """
    _check_compatible(base, tuned)
    tp = dict(tuned.model.named_parameters())
    bp = dict(base.model.named_parameters())
    comps = []
    for comp, names in base.components().items():
        d2 = b2 = 0.0
        n = 0
        for name in names:
            b, t = bp[name].detach().float().cpu(), tp[name].detach().float().cpu()
            d2 += float((t - b).pow(2).sum())
            b2 += float(b.pow(2).sum())
            n += b.numel()
        comps.append(ComponentDiff(comp, d2**0.5, b2**0.5, n))

    head_rows = []
    if heads and base.has("head_weights"):
        for tower, spec in base.towers.items():
            if not spec.blocks or not spec.n_heads or not (spec.qkv or spec.q_proj):
                continue
            shared = (spec.n_kv_heads or spec.n_heads) != spec.n_heads
            for i in range(base.n_layers(tower)):
                hb, ht = base.head_weights(tower, i), tuned.head_weights(tower, i)
                for h in range(hb.n_heads):
                    per, d2, b2 = {}, 0.0, 0.0
                    for key in ("W_Q", "W_K", "W_V", "W_O"):
                        b = getattr(hb, key)[h].float().cpu()
                        t = getattr(ht, key)[h].float().cpu()
                        dd = float((t - b).pow(2).sum())
                        per[key[-1]] = dd**0.5
                        d2 += dd
                        b2 += float(b.pow(2).sum())
                    head_rows.append(HeadDiff(f"{tower}.blocks.{i}.attn.head.{h}", d2**0.5, b2**0.5, per, shared))
    return WeightDiff(comps, head_rows)


@torch.no_grad()
def delta_spectrum(base: Model, tuned: Model, param: str, k: int = 16) -> torch.Tensor:
    """Top-k singular values of tuned - base for one 2-D parameter. A fast drop-off means the
    fine-tune changed that matrix in a few directions (LoRA-like), which makes those directions
    worth reading directly."""
    b = dict(base.model.named_parameters())[param].detach().float().cpu()
    t = dict(tuned.model.named_parameters())[param].detach().float().cpu()
    if b.dim() != 2:
        raise ValueError(f"{param} is {b.dim()}-D; the spectrum needs a matrix")
    return torch.linalg.svdvals(t - b)[:k]
