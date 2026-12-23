"""Weight-space tools: per-head weights reproduce the model's own projections (separate, fused
and grouped-query layouts alike), diffs find a planted change and add up, and weight edits are
exact and always undone. Tiny random-weight models, no downloads."""

import copy

import pytest
import torch
from conftest import _llava, _qwen3, _qwen25
from test_models_contrastive import _clip, _perturb, _siglip

import lever
from lever.intervene import blend, edit_parameters, parameters_of, task_vector
from lever.read import delta_spectrum, weight_diff

BUILDERS = {"clip": lambda: _perturb(_clip()), "siglip": lambda: _perturb(_siglip()),
            "llava": _llava, "qwen2_5_vl": _qwen25, "qwen3_vl": _qwen3}


@pytest.fixture(params=sorted(BUILDERS))
def model(request):
    torch.manual_seed(0)
    return lever.wrap(BUILDERS[request.param]().eval())


def _towers_with_heads(m):
    return [t for t, s in m.towers.items() if s.blocks and s.n_heads and (s.qkv or s.q_proj)]


def test_head_weights_reproduce_projections(model):
    # q/k/v: x @ W[h] + b[h] must equal the model's own projection output for head h's slice
    # (for k/v under GQA: the shared kv head). o: sum_h z_h @ W_O[h] + b_O must equal o_proj(z).
    m = model
    for tower in _towers_with_heads(m):
        spec, block = m.tower(tower), m.block(tower, 0)
        hw = m.head_weights(tower, 0)
        h, kvh = spec.n_heads, spec.n_kv_heads or spec.n_heads
        d = hw.W_Q.shape[1]
        x = torch.randn(5, d)
        with torch.no_grad():
            if spec.qkv:
                outs = block.get_submodule(spec.qkv)(x).chunk(3, -1)
            else:
                outs = [block.get_submodule(p)(x) for p in (spec.q_proj, spec.k_proj, spec.v_proj)]
            for W, b, out, n in [(hw.W_Q, hw.b_Q, outs[0], h), (hw.W_K, hw.b_K, outs[1], kvh), (hw.W_V, hw.b_V, outs[2], kvh)]:
                per = out.unflatten(-1, (n, -1))
                for q in range(h):
                    want = per[:, q // (h // n)]
                    got = x @ W[q] + (b[q] if b is not None else 0)
                    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
            z = torch.randn(5, h, hw.W_O.shape[1])
            want = block.get_submodule(spec.o_proj)(z.flatten(-2))
            got = torch.einsum("nhe,hed->nd", z, hw.W_O) + (hw.b_O if hw.b_O is not None else 0)
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
        assert hw.ov(0).shape == hw.qk(0).shape == (d, d)


def test_components_are_disjoint_and_complete(model):
    comps = model.components()
    names = [n for ns in comps.values() for n in ns]
    assert len(names) == len(set(names)) == len(dict(model.model.named_parameters()))


def _tuned_copy(m, tower, layer, head):
    """Copy of m with one head's V rows changed: a planted fine-tune."""
    tuned = lever.wrap(copy.deepcopy(m.model))
    spec, block = tuned.tower(tower), tuned.block(tower, layer)
    with torch.no_grad():
        if spec.qkv:
            w = block.get_submodule(spec.qkv).weight
            d_head = w.shape[0] // 3 // spec.n_heads
            w[2 * spec.n_heads * d_head + head * d_head:][:d_head] += 1.0
        else:
            w = block.get_submodule(spec.v_proj).weight
            d_head = w.shape[0] // (spec.n_kv_heads or spec.n_heads)
            w[head * d_head:(head + 1) * d_head] += 1.0
    return tuned


def test_diff_is_zero_on_itself_and_finds_a_planted_head(model):
    m = model
    assert weight_diff(m, m).delta_norm == 0.0
    tower = _towers_with_heads(m)[-1]
    tuned = _tuned_copy(m, tower, 1, 0)
    wd = weight_diff(m, tuned)
    top = wd.ranked(by="delta_norm", k=1)[0]
    assert top.name == f"{tower}.blocks.1.attn"
    head = wd.ranked(by="delta_norm", heads=True, k=1)[0]
    assert head.name == f"{tower}.blocks.1.attn.head.0" and head.per_matrix["Q"] == 0.0
    # Components partition the model, so their changes add up to the whole.
    with torch.no_grad():
        total = sum(float((a - b).pow(2).sum()) for a, b in zip(tuned.model.parameters(), m.model.parameters())) ** 0.5
    assert wd.delta_norm == pytest.approx(total, rel=1e-5)
    # A one-head change to one matrix is low rank: the spectrum has a single nonzero value.
    changed = [n for n in parameters_of(m, [f"{tower}.blocks.1.attn"])
               if m.model.get_parameter(n).dim() == 2
               and not torch.equal(m.model.get_parameter(n), tuned.model.get_parameter(n))]
    sv = delta_spectrum(m, tuned, changed[0], k=4)
    assert sv[0] > 0 and sv[1:].abs().max() < 1e-4 * sv[0]


def test_blend_and_task_vector_are_exact_and_restored():
    torch.manual_seed(0)
    base = lever.wrap(_qwen25().eval())
    tuned = lever.wrap(copy.deepcopy(base.model))
    with torch.no_grad():
        for p in tuned.model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    from conftest import qwen_inputs
    inputs = qwen_inputs(base.model)

    def logits(m):
        with torch.no_grad():
            return m.model(**inputs).logits

    want, orig = logits(tuned), logits(base)
    with blend(base, tuned, 1.0):
        torch.testing.assert_close(logits(base), want, atol=1e-4, rtol=1e-4)
    with blend(base, tuned, 0.0):
        torch.testing.assert_close(logits(base), orig)
    with task_vector(base, base, tuned, scale=1.0):
        torch.testing.assert_close(logits(base), want, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(logits(base), orig)  # everything restored

    # Restricting to components only touches their parameters.
    touched = set(parameters_of(base, ["lm.blocks.*.mlp"]))
    before = {n: p.clone() for n, p in base.model.named_parameters()}
    with blend(base, tuned, 1.0, components=["lm.blocks.*.mlp"]):
        for n, p in base.model.named_parameters():
            assert torch.equal(p, before[n]) != (n in touched)
    with pytest.raises(KeyError):
        parameters_of(base, ["nope.*"])


def test_failed_edit_still_restores():
    torch.manual_seed(0)
    m = lever.wrap(_perturb(_clip()))
    before = [p.clone() for p in m.model.parameters()]
    with pytest.raises(RuntimeError):
        with edit_parameters(m, lambda n, p: torch.zeros_like(p)):
            raise RuntimeError("experiment crashed")
    assert all(torch.equal(a, b) for a, b in zip(before, m.model.parameters()))
