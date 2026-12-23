"""Per-architecture adapters and loading. Importing this package registers every adapter, so
`lever.wrap(model)` finds the right one by `config.model_type`.

    contrastive   CLIP, SigLIP
    llava         LLaVA (CLIP or SigLIP tower)
    qwen_vl       Qwen2.5-VL, Qwen3-VL
"""

from lever.models.contrastive import CLIPAdapter, SiglipAdapter
from lever.models.llava import LlavaAdapter
from lever.models.loading import chat_inputs, load, pick_device, pixels
from lever.models.qwen_vl import Qwen3VLAdapter, Qwen25VLAdapter

__all__ = [
    "CLIPAdapter", "SiglipAdapter", "LlavaAdapter", "Qwen25VLAdapter", "Qwen3VLAdapter",
    "load", "chat_inputs", "pixels", "pick_device",
]
