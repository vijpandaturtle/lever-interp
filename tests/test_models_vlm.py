"""LLaVA, Qwen2.5-VL and Qwen3-VL adapters: canonical names land on the right modules, the lm
readout is exact, and the capability flags tell the truth (Qwen3's DeepStack breaks strict residuals).
Tiny random-weight models, no downloads."""

import pytest
import torch

import lever
from lever.models import LlavaAdapter, Qwen3VLAdapter, Qwen25VLAdapter


def test_wrap_picks_adapter_by_model_type(tiny):
    m, _ = tiny
    expected = {"llava": LlavaAdapter, "qwen2_5_vl": Qwen25VLAdapter, "qwen3_vl": Qwen3VLAdapter}[m.model_type]
    assert type(m.adapter) is expected


def test_record_shapes_and_image_grid(tiny):
    m, inputs = tiny
    with torch.no_grad(), m.record(["lm.blocks.*.resid_post", "projector.out", "vision.blocks.0.attn.z"]) as cache:
        m.model(**inputs)
    seq = inputs["input_ids"].shape[1]
    for i in range(m.n_layers("lm")):
        assert cache[f"lm.blocks.{i}.resid_post"].shape == (1, seq, 64)
    image = m.adapter.modality_masks(inputs)["image"]
    n_img = int(image.sum())
    assert cache["projector.out"].numel() == n_img * 64  # projector output = LM-space image embeddings
    h, w = m.adapter.image_grid(inputs)
    assert h * w == n_img
    assert cache["vision.blocks.0.attn.z"].shape[-2] == m.tower("vision").n_heads


def test_logit_lens_on_last_block_matches_model_logits(tiny):
    m, inputs = tiny
    last = f"lm.blocks.{m.n_layers('lm') - 1}.resid_post"
    with torch.no_grad(), m.record([last]) as cache:
        out = m.model(**inputs)
    lens = lever.logit_lens(m, cache[last])
    torch.testing.assert_close(lens, out.logits.float().log_softmax(-1), atol=1e-4, rtol=1e-4)
    assert len(lever.top_tokens(m, lens[0, :3], k=2)[0]) == 2


def test_strict_residual_flag_is_honest(tiny):
    # Where the adapter claims strict_residual, block i's output is block i+1's input. Qwen3 injects
    # DeepStack features after block 0 (deepstack_visual_indexes=[0]), so there they must differ.
    m, inputs = tiny
    with torch.no_grad(), m.record(["lm.blocks.0.resid_post", "lm.blocks.1.resid_pre"]) as cache:
        m.model(**inputs)
    same = torch.allclose(cache["lm.blocks.0.resid_post"], cache["lm.blocks.1.resid_pre"])
    assert same == m.has("strict_residual")


def test_ablating_image_input_changes_output(tiny):
    m, inputs = tiny
    with torch.no_grad():
        clean = m.model(**inputs).logits
        with m.patch({"projector.out": torch.zeros_like}):
            ablated = m.model(**inputs).logits
    assert not torch.allclose(clean[0, -1], ablated[0, -1])


def test_qwen3_deepstack_bypasses_the_projector(tiny):
    m, inputs = tiny
    if m.model_type != "qwen3_vl":
        pytest.skip("DeepStack is Qwen3-only")
    with torch.no_grad():
        with m.patch({"projector.out": torch.zeros_like}):
            proj_only = m.model(**inputs).logits
        with m.patch({"projector.out": torch.zeros_like, "deepstack.blocks.*.resid_post": torch.zeros_like}):
            all_vision = m.model(**inputs).logits
    assert not torch.allclose(proj_only, all_vision)
