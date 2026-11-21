"""CLIP and SigLIP adapters: every canonical name lands on the module it claims to, checked against
the model's own outputs, so Phase 1's patching sweeps measure what their names say.

Each test runs on tiny random-weight CLIP and SigLIP. LayerNorms and biases are perturbed away from
their identity/zero init, otherwise a wrong path through a LayerNorm or a missed bias could still
give matching numbers.
"""

import pytest
import torch
from conftest import TINY_VIT
from transformers import CLIPConfig, CLIPModel, SiglipConfig, SiglipModel

import lever
from lever.adapters import CLIPAdapter, SiglipAdapter
from lever.core import CapabilityError

TEXT = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2)


def _perturb(model):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n or "layrnorm" in n or n.endswith("bias"):
                p.add_(0.1 * torch.randn_like(p))
    return model.eval()


def _clip():
    cfg = CLIPConfig(text_config=TEXT, vision_config=TINY_VIT | dict(num_attention_heads=4), projection_dim=16)
    return CLIPModel(cfg)


def _siglip():
    cfg = SiglipConfig(text_config=TEXT, vision_config=TINY_VIT | dict(num_attention_heads=4))
    return SiglipModel(cfg)


@pytest.fixture(params=["clip", "siglip"])
def enc(request):
    torch.manual_seed(0)
    hf = _perturb({"clip": _clip, "siglip": _siglip}[request.param]())
    inputs = dict(pixel_values=torch.randn(2, 3, 32, 32), input_ids=torch.randint(3, 99, (2, 7)))
    return lever.wrap(hf), inputs


def test_wrap_picks_adapter_by_model_type(enc):
    m, _ = enc
    expected = {"clip": CLIPAdapter, "siglip": SiglipAdapter}[m.model.config.model_type]
    assert type(m.adapter) is expected


@pytest.mark.parametrize("tower", ["vision", "text"])
def test_embed_and_resid_post_match_hf_hidden_states(enc, tower):
    # HF's own output_hidden_states is the ground truth: entry 0 is what enters block 0, entry i + 1
    # is block i's output. Catches wrong module paths and the pre-LN difference between families.
    m, inputs = enc
    sub = m.model.vision_model if tower == "vision" else m.model.text_model
    arg = {"pixel_values": inputs["pixel_values"]} if tower == "vision" else {"input_ids": inputs["input_ids"]}
    with torch.no_grad(), m.record([f"{tower}.embed", f"{tower}.blocks.*.resid_post"]) as cache:
        hs = sub(**arg, output_hidden_states=True).hidden_states
    n = m.n_layers(tower)
    assert len(hs) == n + 1
    torch.testing.assert_close(cache[f"{tower}.embed"], hs[0])
    for i in range(n):
        torch.testing.assert_close(cache[f"{tower}.blocks.{i}.resid_post"], hs[i + 1])


def test_resid_pre_is_previous_resid_post(enc):
    m, inputs = enc
    with torch.no_grad(), m.record(["vision.blocks.*.resid_pre", "vision.blocks.*.resid_post"]) as cache:
        m.model.vision_model(pixel_values=inputs["pixel_values"])
    assert m.has("strict_residual")
    for i in range(1, m.n_layers("vision")):
        torch.testing.assert_close(cache[f"vision.blocks.{i}.resid_pre"], cache[f"vision.blocks.{i - 1}.resid_post"])


def test_attn_z_is_per_head_and_reconstructs_attn_out(enc):
    # out_proj(concat of per-head z) must equal the attention output exactly. That checks the
    # pre-hook really sees out_proj's input and that the head split is [n_heads, head_dim], not
    # some other factorisation of the same width. (Zeroing z can't be compared with zeroing
    # attn.out here as in the Qwen test: out_proj has a bias, so out_proj(0) != 0.)
    m, inputs = enc
    vc = m.model.config.vision_config
    with torch.no_grad(), m.record(["vision.blocks.1.attn.z", "vision.blocks.1.attn.out"]) as cache:
        m.model.vision_model(pixel_values=inputs["pixel_values"])
    z = cache["vision.blocks.1.attn.z"]
    assert z.shape[-2:] == (vc.num_attention_heads, vc.hidden_size // vc.num_attention_heads)
    out_proj = m.model.vision_model.encoder.layers[1].self_attn.out_proj
    with torch.no_grad():
        torch.testing.assert_close(out_proj(z.flatten(-2)), cache["vision.blocks.1.attn.out"])


def test_out_is_the_embedding_zero_shot_scores_use(enc):
    m, inputs = enc
    with torch.no_grad(), m.record(["vision.out", "text.out"]) as cache:
        out = m.model(**inputs)
    for name, ref in [("vision.out", out.image_embeds), ("text.out", out.text_embeds)]:
        emb = cache[name]
        torch.testing.assert_close(emb / emb.norm(dim=-1, keepdim=True), ref)


def test_patch_is_total_effect_and_hooks_are_removed(enc):
    m, inputs = enc
    with torch.no_grad():
        base = m.model(**inputs).logits_per_image
        with m.patch({"vision.blocks.*.attn.z": lambda z: z, "vision.embed": lambda x: x}):
            same = m.model(**inputs).logits_per_image
        torch.testing.assert_close(base, same)
        with m.patch({"vision.blocks.0.mlp.out": torch.zeros_like}):
            ablated = m.model(**inputs).logits_per_image
        assert not torch.allclose(base, ablated)  # an early edit reaches the final score
        torch.testing.assert_close(m.model(**inputs).logits_per_image, base)  # nothing left attached


def test_hook_names_and_capabilities(enc):
    m, _ = enc
    names = m.hook_names()
    for n in ["vision.embed", "vision.final_norm", "vision.out", "text.out",
              "vision.blocks.0.attn.z", "text.blocks.1.mlp.out"]:
        assert n in names
    with pytest.raises(KeyError):
        m.resolve("lm.blocks.0.resid_post")
    with pytest.raises(CapabilityError):
        m.require("unembed")
    with pytest.raises(CapabilityError):
        m.require("modality_positions")
