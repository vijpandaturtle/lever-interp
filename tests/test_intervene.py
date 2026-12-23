"""lever.intervene ablation and steering: each reduces to an exact known patch on edge cases, and
masks restrict effects to what they name."""

import torch

import lever
from lever.intervene import ablate, diff_of_means, mean_activations, steer


def _logits(m, inputs):
    with torch.no_grad():
        return m.model(**inputs).logits


def test_zero_ablation_equals_zero_patch_and_is_removed(tiny):
    m, inputs = tiny
    base = _logits(m, inputs)
    with m.patch({"projector.out": torch.zeros_like}):
        want = _logits(m, inputs)
    with ablate(m, ["projector.out"]):
        got = _logits(m, inputs)
    torch.testing.assert_close(got, want)
    torch.testing.assert_close(_logits(m, inputs), base)


def test_head_mask_selects_heads(tiny):
    m, inputs = tiny
    site = "lm.blocks.1.attn.z"
    n_heads = m.tower("lm").n_heads
    base = _logits(m, inputs)
    with ablate(m, [site], heads=range(n_heads)):
        every = _logits(m, inputs)
    with m.patch({site: torch.zeros_like}):
        torch.testing.assert_close(every, _logits(m, inputs))
    with ablate(m, [site], heads=[0]):
        one = _logits(m, inputs)
    assert not torch.allclose(one, base) and not torch.allclose(one, every)


def test_mean_of_a_single_input_is_a_noop_and_empty_positions_too(tiny):
    m, inputs = tiny
    base = _logits(m, inputs)
    names = ["lm.blocks.*.mlp.out"]
    mean = mean_activations(m, names, [inputs], lambda b: m.model(**b))
    assert set(mean) == {f"lm.blocks.{i}.mlp.out" for i in range(m.n_layers("lm"))}
    with ablate(m, names, mean=mean):
        torch.testing.assert_close(_logits(m, inputs), base, atol=1e-5, rtol=1e-4)
    seq = inputs["input_ids"].shape[1]
    with ablate(m, names, positions=torch.zeros(1, seq, dtype=torch.bool)):
        torch.testing.assert_close(_logits(m, inputs), base)


def test_steering_only_moves_steered_and_later_positions(tiny):
    # Causal LM: steering the last position can't change logits at earlier positions.
    m, inputs = tiny
    base = _logits(m, inputs)
    seq = inputs["input_ids"].shape[1]
    last = torch.zeros(1, seq, dtype=torch.bool)
    last[0, -1] = True
    v = torch.randn(64)
    with steer(m, "lm.blocks.0.resid_post", v, scale=5.0, positions=last):
        got = _logits(m, inputs)
    torch.testing.assert_close(got[:, :-1], base[:, :-1])
    assert not torch.allclose(got[:, -1], base[:, -1])
    with steer(m, "lm.blocks.0.resid_post", torch.zeros(64)):
        torch.testing.assert_close(_logits(m, inputs), base)


def test_diff_of_means():
    a, b = torch.ones(4, 3, 8), torch.zeros(2, 8)
    torch.testing.assert_close(diff_of_means(a, b), torch.ones(8))
    assert lever.diff_of_means is diff_of_means
