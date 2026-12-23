"""lever.read.image_features: per-layer means and embeddings match HF's own outputs, for both
dual-encoder families, with CLS split out only where it exists."""

import pytest
import torch
from test_models_contrastive import _clip, _perturb, _siglip

import lever


@pytest.mark.parametrize("family", ["clip", "siglip"])
def test_features_match_hidden_states(family):
    torch.manual_seed(0)
    hf = _perturb({"clip": _clip, "siglip": _siglip}[family]())
    m = lever.wrap(hf)
    pv = torch.randn(3, 3, 32, 32)
    f = lever.image_features(m, pv, batch_size=2)
    with torch.no_grad():
        hs = torch.stack(hf.vision_model(pixel_values=pv, output_hidden_states=True).hidden_states)
        emb = hf.get_image_features(pixel_values=pv)
    emb = getattr(emb, "pooler_output", emb)
    n_pre = 1 if family == "clip" else 0
    assert f.patch_means.shape == (m.n_layers("vision") + 1, 3, hs.shape[-1])
    torch.testing.assert_close(f.patch_means, hs[:, :, n_pre:].mean(2), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(f.embeds, emb / emb.norm(dim=-1, keepdim=True), atol=1e-5, rtol=1e-4)
    assert (f.prefix is None) == (family == "siglip")
