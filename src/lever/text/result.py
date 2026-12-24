"""The plain result shape every `lever.text` function returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class InterpResult:
    """Raw output of one interpretability computation: the numbers (`data`) and any plots saved along the way."""

    data: dict
    plot_paths: list[Path] = field(default_factory=list)
