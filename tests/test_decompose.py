import torch

import lever


def test_decomposition_sums_to_image_embedding(tiny_clip):
    m, pv = tiny_clip
    comps, names = lever.decompose_image_embedding(m, pv)
    assert comps.shape[:2] == (2, len(names))
    assert len([n for n in names if ".H" in n]) == m.n_layers("vision") * m.tower("vision").n_heads
    expected = m.model.visual_projection(m.model.vision_model(pixel_values=pv).pooler_output)
    torch.testing.assert_close(comps.sum(1), expected, atol=1e-5, rtol=1e-4)


def test_joint_lens_on_final_cls_equals_image_embedding(tiny_clip):
    m, pv = tiny_clip
    last = f"vision.blocks.{m.n_layers('vision') - 1}.resid_post"
    with torch.no_grad(), m.record([last]) as cache:
        emb = m.model.visual_projection(m.model.vision_model(pixel_values=pv).pooler_output)
    torch.testing.assert_close(lever.joint_lens(m, cache[last][:, 0]), emb / emb.norm(dim=-1, keepdim=True))
