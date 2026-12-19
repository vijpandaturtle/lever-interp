"""Plots for lever results. Depends on tensors and `Result`s only, never on a model, so a saved
result can be plotted anywhere without loading weights. Needs matplotlib.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError("lever.viz needs matplotlib") from e
    return plt


def heatmap(values: torch.Tensor, rows: Sequence[str], cols: Sequence[str], *, title: str = "",
            diverging: bool = True, ax=None):
    """[rows, cols] grid, e.g. `PatchSweep.matrix()` (sites x groups) or direct effects (layers x
    heads). Diverging maps are centred on 0 so sign is readable at a glance."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(max(4, 0.5 * len(cols) + 2), max(3, 0.3 * len(rows) + 1)))
    v = values.detach().float().cpu().numpy()
    if diverging:
        lim = float(abs(v[v == v]).max()) if (v == v).any() else 1.0
        lim = lim or 1.0
        im = ax.imshow(v, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    else:
        im = ax.imshow(v, cmap="magma", aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(rows)), rows, fontsize=7)
    ax.set_title(title, fontsize=9)
    ax.figure.colorbar(im, ax=ax)
    return ax


def patch_maps(maps: Sequence[torch.Tensor], titles: Sequence[str], image=None, *, cmap: str = "magma"):
    """A row of per-token spatial maps ([h, w] each, e.g. a lens score reshaped with
    `adapter.image_grid`), optionally preceded by the input image."""
    plt = _plt()
    n = len(maps) + (image is not None)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3), squeeze=False)
    axes = list(axes[0])
    if image is not None:
        axes[0].imshow(image)
        axes[0].set_title("input", fontsize=8)
    for ax, mp, t in zip(axes[image is not None:], maps, titles):
        mp = mp.detach().float().cpu().numpy()
        ax.imshow(mp, cmap=cmap)
        ax.set_title(f"{t}\nmax={mp.max():.2g}", fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return fig
