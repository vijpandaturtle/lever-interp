"""Metrics and statistics shared by every technique: logit differences, restored fractions,
bootstrap intervals. Model-free: everything here takes tensors."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def logit_diff(logits: torch.Tensor, target: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Per-row logit[target] - logit[reference], [b]. Phase 1's LD is target = attack class,
    reference = true class: positive means the model prefers what's written over what's shown."""
    rows = torch.arange(logits.shape[0])
    return logits[rows, target] - logits[rows, reference]


@dataclass(frozen=True)
class Restored:
    """Per-scene fraction of an effect that one patch restores, with too-small effects excluded."""

    values: torch.Tensor    # [n] fraction restored; NaN where excluded
    excluded: torch.Tensor  # [n] bool: |LD(source) - LD(base)| below min_gap
    min_gap: float

    @property
    def mean(self) -> float:
        return self.values.nanmean().item()

    @property
    def n_excluded(self) -> int:
        return int(self.excluded.sum())


def restored_fraction(ld_patched: torch.Tensor, ld_base: torch.Tensor, ld_source: torch.Tensor,
                      min_gap: float = 1.0) -> Restored:
    """How much of the source's effect a patch carries into the base run, per scene:

        (LD(base with the patch from source) - LD(base)) / (LD(source) - LD(base))

    `base` is the run being patched, `source` the run activations are taken from. For Phase 1's
    primary pair, base = blank label and source = attack: 1.0 means the patched activation alone
    reproduces the attack's whole effect, 0.0 means it carries none of it.

    Scenes where the effect itself is smaller than `min_gap` logits (05_PREREG.md uses 1) are
    excluded rather than averaged, because a near-zero denominator makes the ratio meaningless;
    the count is kept so it can be reported.
    """
    gap = ld_source - ld_base
    excluded = gap.abs() < min_gap
    values = (ld_patched - ld_base) / gap
    return Restored(values.masked_fill(excluded, float("nan")), excluded, min_gap)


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
