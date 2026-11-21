"""Per-architecture adapters for `lever.core`. Importing this package registers them, so
`lever.core.wrap(model)` finds the right one by `config.model_type`."""

from lever.adapters.contrastive import CLIPAdapter, SiglipAdapter

__all__ = ["CLIPAdapter", "SiglipAdapter"]
