"""Model-agnostic machinery: canonical hook names, adapters, and the `Model` handle.

Nothing in here knows about a specific architecture; that lives in `lever.models`.
"""

from lever.core.hooks import patch_output, record
from lever.core.model import (
    BLOCK_SITES,
    TOWER_SITES,
    Adapter,
    Capability,
    CapabilityError,
    HeadWeights,
    HookPoint,
    Model,
    Site,
    TowerSpec,
    adapter_for,
    register,
    wrap,
)

__all__ = [
    "Model", "wrap", "Adapter", "TowerSpec", "Site", "HookPoint", "HeadWeights", "Capability", "CapabilityError",
    "register", "adapter_for", "BLOCK_SITES", "TOWER_SITES", "record", "patch_output",
]
