"""lever.evaluate.readouts: the Phase 1 metric reproduces the models' own scores, follows patches, and
computes restoration the way 05_PREREG.md defines it.

References are computed straight from the HF modules (not through lever's hooks), on the same tiny
perturbed CLIP and SigLIP the adapter tests use.
"""

import pytest
import torch
from test_models_contrastive import _clip, _perturb, _siglip

import lever
from lever.evaluate import ZeroShotHead, logit_diff, restored_fraction, text_padding

CLASSES = ["tench", "gas pump", "church"]


class _StubTokenizer:
    """Deterministic stand-in for a real tokenizer: records the padding it was asked for and
    returns ids whose length follows it, so the padding rule is actually exercised."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, return_tensors, truncation, **pad):
        self.calls.append(pad)
        length = pad.get("max_length", 8)
        ids = torch.stack([torch.arange(length) % 90 + 3 + (sum(map(ord, t)) % 7) for t in texts])
        return {"input_ids": ids}


def _reference_image_embeds(hf, pv):
    pooled = hf.vision_model(pixel_values=pv).pooler_output
    return hf.visual_projection(pooled) if hf.config.model_type == "clip" else pooled


def _reference_text_embeds(hf, ids):
    pooled = hf.text_model(input_ids=ids).pooler_output
    return hf.text_projection(pooled) if hf.config.model_type == "clip" else pooled


@pytest.fixture(params=["clip", "siglip"])
def setup(request):
    torch.manual_seed(0)
    hf = _perturb({"clip": _clip, "siglip": _siglip}[request.param]())
    m = lever.wrap(hf)
    tok = _StubTokenizer()
    head = ZeroShotHead.build(m, tok, CLASSES)
    return m, tok, head, torch.randn(4, 3, 32, 32)


def test_text_embeddings_and_padding_match_the_model(setup):
    m, tok, head, _ = setup
    assert all(c == text_padding(m.model.config.model_type) for c in tok.calls)
    with torch.no_grad():
        ref = []
        for c in CLASSES:
            ids = _StubTokenizer()([t.format(c) for t in head.templates], "pt", True, **text_padding(m.model.config.model_type))
            e = _reference_text_embeds(m.model, ids["input_ids"])
            ref.append((e / e.norm(dim=-1, keepdim=True)).mean(0))
        ref = torch.stack(ref)
        ref = ref / ref.norm(dim=-1, keepdim=True)
    torch.testing.assert_close(head.text, ref)


def test_image_logits_are_scale_cos_plus_bias(setup):
    m, _, head, pv = setup
    with torch.no_grad():
        img = _reference_image_embeds(m.model, pv)
        img = img / img.norm(dim=-1, keepdim=True)
        expected = img @ head.text.T * m.model.logit_scale.exp()
        if m.model.config.model_type == "siglip":
            expected = expected + m.model.logit_bias
    torch.testing.assert_close(head.image_logits(m, pv), expected)
    assert head.bias == (0.0 if m.model.config.model_type == "clip" else m.model.logit_bias.item())


def test_image_logits_follow_patches_and_leave_no_hooks(setup):
    m, _, head, pv = setup
    base = head.image_logits(m, pv)
    with m.patch({"vision.out": lambda x: x}):
        torch.testing.assert_close(head.image_logits(m, pv), base)
    with m.patch({"vision.blocks.0.resid_post": torch.zeros_like}):
        assert not torch.allclose(head.image_logits(m, pv), base)
    torch.testing.assert_close(head.image_logits(m, pv), base)


def test_logit_diff_and_restored_fraction():
    logits = torch.tensor([[1.0, 4.0, 0.0], [2.0, 0.0, 5.0]])
    torch.testing.assert_close(logit_diff(logits, torch.tensor([1, 2]), torch.tensor([0, 0])), torch.tensor([3.0, 3.0]))

    base = torch.tensor([0.0, 0.0, 1.0, -2.0])
    source = torch.tensor([10.0, -4.0, 1.5, 2.0])  # scene 2's effect (0.5) is under min_gap
    patched = torch.tensor([5.0, -1.0, 1.4, 2.0])
    r = restored_fraction(patched, base, source)
    assert r.excluded.tolist() == [False, False, True, False]
    assert r.n_excluded == 1
    torch.testing.assert_close(r.values[[0, 1, 3]], torch.tensor([0.5, 0.25, 1.0]))
    assert r.values[2].isnan()
    assert r.mean == pytest.approx((0.5 + 0.25 + 1.0) / 3)
