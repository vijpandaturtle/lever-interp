"""Load any supported checkpoint by hub id into a `lever.Model`, and build its inputs.

The model class is chosen from the checkpoint's config, so fine-tunes of a supported architecture
(e.g. driving models built on Qwen-VL) load with no registration.
"""

from __future__ import annotations

import torch

from lever.core import Model, wrap

_DUAL_ENCODERS = ("clip", "siglip")


def pick_device() -> torch.device:
    """Same scripts should run on the Mac (MPS) and a rented GPU box without edits."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load(model_id: str, device: torch.device | str | None = None, dtype: torch.dtype | None = None,
         max_pixels: int = 512 * 28 * 28) -> Model:
    """Load model + processor and wrap them.

    Default dtype: fp32 for dual encoders (small, and the direct-effect decomposition sums hundreds
    of terms whose exactness degrades in bf16), bf16 for VLMs. `max_pixels` (Qwen only) caps native
    resolution: an unscaled dashcam frame becomes thousands of image tokens, and caching every layer
    at every position would exhaust memory.
    """
    from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText, AutoProcessor

    device = torch.device(device) if device is not None else pick_device()
    model_type = AutoConfig.from_pretrained(model_id).model_type
    if model_type in _DUAL_ENCODERS:
        cls, dtype = AutoModel, dtype or torch.float32
    else:
        cls, dtype = AutoModelForImageTextToText, dtype or torch.bfloat16
    kw = {"max_pixels": max_pixels} if model_type.startswith("qwen") else {}
    model = cls.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return wrap(model, AutoProcessor.from_pretrained(model_id, **kw))


@torch.no_grad()
def chat_inputs(m: Model, image, prompt: str) -> dict[str, torch.Tensor]:
    """Build VLM inputs exactly as the model's own chat template does.

    Interp results are only meaningful on in-distribution inputs; a hand-rolled prompt with the
    wrong special tokens can change behavior. This also yields the family-specific extras
    (Qwen's image_grid_thw, mm_token_type_ids) that the forward pass requires.
    """
    if m.processor is None:
        raise RuntimeError("no processor attached; build inputs manually or use lever.load")
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    inputs = m.processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    return {k: v.to(m.device) if torch.is_tensor(v) else v for k, v in inputs.items()}


@torch.no_grad()
def pixels(m: Model, images) -> torch.Tensor:
    """Preprocess images for a dual encoder with the checkpoint's own resize/crop/normalize: wrong
    normalization quietly degrades accuracy and contaminates every result."""
    if m.processor is None:
        raise RuntimeError("no processor attached; build inputs manually or use lever.load")
    return m.processor(images=images, return_tensors="pt")["pixel_values"].to(m.device)
