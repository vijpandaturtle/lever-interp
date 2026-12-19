"""lever.intervene.patching: the sweep's numbers obey facts that hold for any weights.

  - Overwriting every token at any site makes the run identical to the source: restoration 1.0.
  - At block 0's input no information has moved between tokens, so if source differs from base in
    one image region, patching that region's tokens restores 1.0 and every other token 0.0.
  - An empty mask changes nothing: 0.0.
These are the sanity checks 05_PREREG.md Amendment 2 requires of the real sweep, run here on tiny
perturbed CLIP and SigLIP.
"""

import pytest
import torch
from test_models_contrastive import _clip, _perturb, _siglip
from test_readouts import _StubTokenizer

import lever
from lever.evaluate import bootstrap_ci
from lever.intervene import patch_sweep, patch_tokens_to_token_mask
from lever.evaluate import ZeroShotHead, logit_diff

PATCH, SIDE = 8, 32  # tiny ViT: 4x4 = 16 patches


@pytest.fixture(params=["clip", "siglip"])
def setup(request):
    torch.manual_seed(0)
    hf = _perturb({"clip": _clip, "siglip": _siglip}[request.param]())
    m = lever.wrap(hf)
    head = ZeroShotHead.build(m, _StubTokenizer(), ["a", "b", "c"])
    n = 6
    base = torch.randn(n, 3, SIDE, SIDE)
    source = base.clone()
    edited = torch.zeros(n, 16, dtype=torch.bool)
    for i in range(n):  # each row edits a different patch, like each scene's word sits elsewhere
        p = (3 * i + 1) % 16
        r, c = divmod(p, 4)
        source[i, :, r * PATCH:(r + 1) * PATCH, c * PATCH:(c + 1) * PATCH] = 3 * torch.randn(3, PATCH, PATCH)
        edited[i, p] = True
    target, ref = torch.full((n,), 1), torch.full((n,), 0)

    def run(pv, rows):
        return logit_diff(head.image_logits(m, pv), target[rows], ref[rows])

    with torch.no_grad():
        n_tokens = hf.vision_model.embeddings(base[:1]).shape[1]
    ink = patch_tokens_to_token_mask(edited, n_tokens)
    groups = {"ink": ink, "rest": ~ink, "all": torch.ones_like(ink), "none": torch.zeros_like(ink)}
    return m, run, base, source, groups


def test_sanity_checks_hold(setup):
    m, run, base, source, groups = setup
    sites = ["vision.blocks.0.resid_pre", "vision.blocks.1.resid_pre", "vision.blocks.1.resid_post"]
    sweep = patch_sweep(m, run, base, source, sites, groups, chunk_size=4, min_gap=0.0)
    for s in sites:
        assert sweep.restored[(s, "all")].values == pytest.approx(1.0, abs=1e-4)
        assert sweep.restored[(s, "none")].values == pytest.approx(0.0, abs=1e-4)
    b0 = "vision.blocks.0.resid_pre"
    assert sweep.restored[(b0, "ink")].values == pytest.approx(1.0, abs=1e-4)
    assert sweep.restored[(b0, "rest")].values == pytest.approx(0.0, abs=1e-4)
    # After a block, attention has mixed tokens, so the ink tokens alone no longer carry everything.
    assert sweep.restored[("vision.blocks.1.resid_post", "rest")].values.abs().max() > 1e-3


def test_chunking_does_not_change_results(setup):
    m, run, base, source, groups = setup
    sites = ["vision.blocks.1.resid_pre"]
    a = patch_sweep(m, run, base, source, sites, groups, chunk_size=6, min_gap=0.0).matrix()
    b = patch_sweep(m, run, base, source, sites, groups, chunk_size=2, min_gap=0.0).matrix()
    torch.testing.assert_close(a, b)


def test_table_and_errors(setup):
    m, run, base, source, groups = setup
    sweep = patch_sweep(m, run, base, source, ["vision.blocks.0.resid_pre"], groups, min_gap=0.0)
    rows = sweep.table(n_boot=200)
    assert [r["group"] for r in rows] == list(groups)
    assert all(r["ci95"][0] <= r["mean"] <= r["ci95"][1] for r in rows)
    with pytest.raises(ValueError):
        patch_sweep(m, run, base, source, ["vision.blocks.*.resid_pre"], groups)
    with pytest.raises(ValueError):
        patch_sweep(m, run, base, source[:3], ["vision.blocks.0.resid_pre"], groups)


def test_token_mask_and_bootstrap():
    pm = torch.tensor([[True, False, False, True]])
    assert patch_tokens_to_token_mask(pm, 5).tolist() == [[False, True, False, False, True]]
    assert patch_tokens_to_token_mask(pm, 4).tolist() == pm.tolist()
    with pytest.raises(ValueError):
        patch_tokens_to_token_mask(pm, 3)
    lo, hi = bootstrap_ci(torch.tensor([1.0, 1.0, float("nan"), 1.0]))
    assert lo == hi == 1.0
