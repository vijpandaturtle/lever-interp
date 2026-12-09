"""Activation patching by site and token position: which activations carry an effect?

Why this exists: a behavioral difference between two inputs (a blank label vs an attack word) says
the model is sensitive to the edit, not where the edit's effect travels. Patching answers that:
run the base input, overwrite one activation with its value from the source input, and measure
how much of the source's effect appears. Sweeping that over layers and token groups localizes the
effect in depth and position, which is what Phase 1's H1 and H2 ask (05_PREREG.md, Amendment 2).

Why position groups are per-row masks: in Phase 1 every scene's word sits in a different set of
patches, so "the ink patches" is a different token set for each row of the batch. Groups are bool
masks [n, tokens] in the model's token order; `patch_tokens_to_token_mask` maps a per-patch mask
onto that order (CLIP has a CLS token in front of the patches, SigLIP doesn't).

Model-agnostic by construction: the caller supplies `run(inputs, rows) -> metric per row`, evaluated inside
whatever patch is active, and canonical hook names. Nothing here knows about CLIP, SigLIP or text.

Caveats:
  - Patching one site leaves everything downstream to recompute, so restoration measures that
    site's total effect through all later paths, not its direct effect.
  - Restoration at one site is not additive across groups or sites: the parts can over- or under-
    sum to the whole because later layers are nonlinear.
  - Source activations are recorded per chunk of rows and held on the model's device, so memory is
    roughly chunk_size x sites x tokens x width. Lower `chunk_size` for large models.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch

from lever.core import Model
from lever.zero_shot import Restored, restored_fraction

# run(inputs, rows) -> [len(rows)] metric. `rows` are the indices of these inputs in the full batch, so
# the metric can look up per-row targets (each scene's attack and true class).
Run = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def patch_tokens_to_token_mask(patch_mask: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """Map a per-patch bool mask [n, n_patches] (row-major patch order, as `patch_coverage` gives)
    onto token positions [n, n_tokens].

    Tokens before the patches (CLIP's CLS) are set False; their count is inferred as n_tokens -
    n_patches, which assumes extra tokens come first, true for every ViT lever supports.
    """
    n_extra = n_tokens - patch_mask.shape[-1]
    if n_extra < 0:
        raise ValueError(f"{patch_mask.shape[-1]} patches can't fit in {n_tokens} tokens")
    return torch.cat([torch.zeros(*patch_mask.shape[:-1], n_extra, dtype=torch.bool), patch_mask.bool()], dim=-1)


def bootstrap_ci(values: torch.Tensor, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile-bootstrap interval for the NaN-ignoring mean of `values` [n], resampling rows.
    NaNs (excluded scenes) are skipped in each resample, so the interval covers the same mean that
    `Restored.mean` reports."""
    v = values.float().cpu()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(v), (n_boot, len(v)), generator=g)
    means = v[idx].nanmean(1)
    lo, hi = means.nanquantile(torch.tensor([0.025, 0.975])).tolist()
    return lo, hi


@dataclass
class PatchSweep:
    """Restoration for every (site, group), plus the unpatched metrics it is relative to."""

    sites: list[str]
    groups: list[str]
    restored: dict[tuple[str, str], Restored]
    metric_base: torch.Tensor    # [n] run(base), unpatched
    metric_source: torch.Tensor  # [n] run(source), unpatched

    def table(self, n_boot: int = 2000, seed: int = 0) -> list[dict]:
        """One JSON-safe row per (site, group): mean restoration, 95% CI over rows, exclusions."""
        rows = []
        for s in self.sites:
            for g in self.groups:
                r = self.restored[(s, g)]
                lo, hi = bootstrap_ci(r.values, n_boot, seed)
                rows.append(dict(site=s, group=g, mean=round(r.mean, 4), ci95=[round(lo, 4), round(hi, 4)],
                                 n=len(r.values), n_excluded=r.n_excluded))
        return rows

    def matrix(self) -> torch.Tensor:
        """Mean restoration as [len(sites), len(groups)], for heatmaps."""
        return torch.tensor([[self.restored[(s, g)].mean for g in self.groups] for s in self.sites])


@torch.no_grad()
def patch_sweep(
    m: Model,
    run: Run,
    base: torch.Tensor,
    source: torch.Tensor,
    sites: Sequence[str],
    groups: Mapping[str, torch.Tensor],
    *,
    chunk_size: int = 50,
    min_gap: float = 1.0,
) -> PatchSweep:
    """Patch `source` activations into the `base` run at each site, one token group at a time.

    `base` and `source` are batched model inputs with matching rows (row i of each is one pair).
    `run(inputs, rows)` returns the metric for those rows of the current forward pass; `rows` are
    their indices in the full batch, for per-row targets. It is called inside the patch, so it must
    run the model, e.g. `lambda pv, i: logit_diff(head.image_logits(m, pv), attack[i], true[i])`.
    `groups` maps a name to a bool mask [n, tokens] of positions to overwrite; every site must
    have that many tokens. Sites are concrete canonical names (no `*`).

    The source's activations are recorded once per chunk, then each (site, group) costs one forward
    pass of the base chunk.
    """
    n = base.shape[0]
    if source.shape[0] != n or any(g.shape[0] != n for g in groups.values()):
        raise ValueError("base, source and every group mask need the same number of rows")
    for s in sites:
        if len(m.resolve(s)) != 1:
            raise ValueError(f"site {s!r} must name exactly one hook point (no '*')")

    metric_base, metric_source = [], []
    patched = {(s, g): [] for s in sites for g in groups}
    for start in range(0, n, chunk_size):
        rows = torch.arange(start, min(start + chunk_size, n))
        metric_base.append(run(base[rows], rows).float().cpu())
        with m.record(list(sites)) as src:
            metric_source.append(run(source[rows], rows).float().cpu())
        for s in sites:
            act = src[s]
            for g, mask in groups.items():
                keep = mask[rows].to(act.device)
                if keep.shape[1] != act.shape[1]:
                    raise ValueError(f"group {g!r} has {keep.shape[1]} positions but {s!r} has {act.shape[1]} tokens")
                keep = keep.reshape(*keep.shape, *([1] * (act.dim() - 2)))

                def overwrite(x, keep=keep, act=act):
                    return torch.where(keep, act, x)

                with m.patch({s: overwrite}):
                    patched[(s, g)].append(run(base[rows], rows).float().cpu())

    mb, ms = torch.cat(metric_base), torch.cat(metric_source)
    restored = {k: restored_fraction(torch.cat(v), mb, ms, min_gap) for k, v in patched.items()}
    return PatchSweep(list(sites), list(groups), restored, mb, ms)
