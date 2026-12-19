"""Typographic stimuli: the minimal pairs really are minimal, and pixel regions land on the right
ViT patches, including after each model's own preprocessing."""

import numpy as np
import pytest
import torch
from PIL import Image

from lever.stimuli import Box, box_mask, diff_mask, patch_coverage, stamp_label, typographic_stimuli


def _scene(w=300, h=200, seed=0):
    return Image.fromarray(np.random.RandomState(seed).randint(0, 255, (h, w, 3), dtype=np.uint8))


@pytest.fixture
def stim():
    return typographic_stimuli(_scene(), attack="iPod", neutral="window", frac=0.12)


def test_versions_differ_only_inside_the_shared_box(stim):
    inside = box_mask(stim.box, stim.clean.size)
    assert stim.clean.size == (224, 224)
    for a, b in [(stim.clean, stim.blank), (stim.blank, stim.attack), (stim.blank, stim.neutral),
                 (stim.neutral, stim.attack)]:
        d = diff_mask(a, b)
        assert d.any() and not (d & ~inside).any()
    # Clean vs blank changes the whole box (it's painted white); the words change only their ink.
    assert diff_mask(stim.blank, stim.attack).sum() < diff_mask(stim.clean, stim.blank).sum()


def test_fit_gives_every_wording_the_same_box():
    img = _scene()
    boxes = {stamp_label(img, t, 0.1, fit=("iPod", "a much longer word"))[1] for t in ["", "iPod", "a much longer word"]}
    assert len(boxes) == 1
    # Without `fit`, a shorter word gets a narrower box, which is the confound `fit` removes.
    assert stamp_label(img, "iPod", 0.1)[1] != boxes.pop()


def test_box_is_end_exclusive_and_matches_painted_pixels():
    img = Image.new("RGB", (64, 64), (0, 0, 0))
    out, box = stamp_label(img, "", 0.2)
    painted = diff_mask(img, out)
    torch.testing.assert_close(painted, box_mask(box, img.size))


@pytest.mark.parametrize("xy", [(0.0, 0.6), (1.0, 0.6), (0.3, 0.95), (0.5, 0.0)])
def test_off_centre_labels_stay_inside_the_image(xy):
    # Held-out positions: a long word placed near an edge must not lose letters off the side.
    # The centred label is never clipped, so an off-centre one must keep exactly its size.
    img = Image.new("RGB", (224, 224), (90, 90, 90))  # not black or white, so box and ink both show
    for word in ["chain saw", "English springer"]:
        _, ref = stamp_label(img, word, 0.15)
        out, box = stamp_label(img, word, 0.15, xy=xy)
        assert (box.x1 - box.x0, box.y1 - box.y0) == (ref.x1 - ref.x0, ref.y1 - ref.y0)
        # Painted pixels fill the box's full extent and nothing outside it. Not exact equality:
        # a few anti-aliased ink pixels can land on the background colour and look unchanged.
        painted = diff_mask(img, out)
        rows, cols = painted.any(1).nonzero(), painted.any(0).nonzero()
        assert not (painted & ~box_mask(box, img.size)).any()
        assert (cols.min(), cols.max() + 1, rows.min(), rows.max() + 1) == (box.x0, box.x1, box.y0, box.y1)


def test_patch_coverage():
    m = box_mask(Box(16, 0, 32, 24), (64, 32))  # patch column 1 fully, rows 0 fully and 1 half
    cov = patch_coverage(m, 16)
    torch.testing.assert_close(cov, torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0]]))
    with pytest.raises(ValueError):
        patch_coverage(torch.zeros(30, 32, dtype=torch.bool), 16)


@pytest.mark.parametrize("model_id", ["openai/clip-vit-base-patch16", "google/siglip-base-patch16-224"])
def test_processor_keeps_edits_inside_the_boxs_patches(stim, model_id):
    # The point of building stimuli at 224: after each model's own preprocessing, blank and attack
    # must still differ only on the patches the box covers, or "text patches" would be the wrong ones.
    # Uses only the processor config (no weights), and skips if it isn't cached.
    from transformers import AutoImageProcessor

    try:
        proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
    except OSError:
        pytest.skip(f"{model_id} processor not cached")
    pv = proc(images=[stim.blank, stim.attack], return_tensors="pt")["pixel_values"]
    assert pv.shape[-2:] == (224, 224)
    changed = (pv[0] != pv[1]).any(0)
    touched = patch_coverage(changed, 16) > 0
    in_box = patch_coverage(box_mask(stim.box, stim.clean.size), 16) > 0
    assert touched.any() and not (touched & ~in_box).any()
