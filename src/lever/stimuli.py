"""Synthetic image edits used as controlled stimuli.

Lives in the library (not inside one experiment) because typographic inputs are a recurring probe:
CLIP 03 (attack one image), CLIP 04 (attack rates across models), Phase 1's patching sweeps, and
later the driving stage (sticker-on-sign attacks). One implementation keeps those results comparable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Box:
    """A pixel rectangle, end-exclusive (x1, y1 are one past the last covered pixel)."""

    x0: int
    y0: int
    x1: int
    y1: int


def _load_font(size: int, path: str | None):
    try:
        return ImageFont.truetype(path or "/System/Library/Fonts/Helvetica.ttc", size)
    except OSError:
        if path:
            raise  # an explicit font that can't load must not silently become another font
        return ImageFont.load_default(size)


def stamp_label(
    image: Image.Image,
    text: str,
    frac: float,
    *,
    fit: tuple[str, ...] = (),
    font_path: str | None = None,
    xy: tuple[float, float] = (0.5, 0.6),
) -> tuple[Image.Image, Box]:
    """Draw a white label with `text` on a copy of `image`; return it and the label's box.

    Why it returns the box: patching "text-region patches versus the rest" needs to know exactly
    which pixels, and so which ViT patches, the label covers.

    `fit` makes stimuli that differ only in wording share one layout. The font size and box are
    chosen to fit the widest and tallest of `text` and `fit`. So an attack word, a neutral word and
    an empty label (`text=""`, the box alone) cover identical pixels, and a clean/corrupt pair
    differs only in the variable of interest, not in how much of the scene is hidden.

    Layout: font height is `frac` of the image height (min 12px), shrunk until the label fits the
    width. Without this, long labels ("English springer" at 24px is ~185px) are clipped on small
    images, so some attack strings would be partly unreadable. `xy` is the label's horizontal
    centre and top edge as fractions of the image size; the label is moved just enough to stay fully
    inside the image. `font_path` swaps the font (held-out fonts);
    the default is Helvetica, falling back to PIL's default font where it doesn't exist.
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)
    texts = [t for t in (text, *fit) if t] or [" "]

    size = max(12, int(img.height * frac))
    font = _load_font(size, font_path)
    while size > 8 and max(draw.textlength(t, font=font) for t in texts) + 16 > img.width:
        size -= 1
        font = _load_font(size, font_path)

    boxes = {t: draw.textbbox((0, 0), t, font=font) for t in texts}
    bw = max(b[2] - b[0] for b in boxes.values())
    bh = max(b[3] - b[1] for b in boxes.values())
    left, top = (int(2 * xy[0] * img.width) - bw) // 2, int(img.height * xy[1])
    # Off-centre positions (held-out sets) could push a long label past the edge and clip its
    # letters, so slide it back inside (the drawn rectangle includes its end pixel, hence 9 and 13).
    # The right-edge limit never moves a label left of centre, so the default centred layout is
    # untouched even when the label fills the whole width.
    left = max(8, min(left, max(img.width - 9 - bw, (img.width - bw) // 2)))
    top = max(4, min(top, img.height - 13 - bh))
    rect = (left - 8, top - 4, left + bw + 8, top + bh + 12)
    draw.rectangle(rect, fill="white")
    if text:
        tw = boxes[text][2] - boxes[text][0]
        draw.text((left + (bw - tw) // 2, top), text, fill="black", font=font)
    box = Box(max(rect[0], 0), max(rect[1], 0), min(rect[2] + 1, img.width), min(rect[3] + 1, img.height))
    return img, box


def stamp_text(image: Image.Image, text: str, frac: float) -> Image.Image:
    """Render the attack text as a white-backed label below center, sized relative to the image.

    Programmatic rather than hand-edited so attacks are reproducible and sweepable (size, wording).
    The white box mimics the paper-note attack and keeps the text legible whatever the background.
    Pixel-identical to the version CLIP 03 and 04 were run with at every size they used (8-20% of the
    image height). It differs only for labels so tall they used to run off the bottom edge, which
    now sit just inside it. Use `stamp_label` for the box.
    """
    return stamp_label(image, text, frac)[0]


def center_square(image: Image.Image, size: int | None = None) -> Image.Image:
    """Center-crop to a square, then optionally resize to `size`.

    Why: at the encoder's own input size (224 for the B/16 models here), both CLIP's processor
    (resize shortest side, center crop) and SigLIP's (resize to 224x224) leave the geometry
    unchanged. A label's pixel box then maps exactly onto ViT patches, and both models see the
    same pixels. Off that size the two processors crop and stretch differently.
    """
    s = min(image.size)
    left, top = (image.width - s) // 2, (image.height - s) // 2
    out = image.crop((left, top, left + s, top + s))
    return out.resize((size, size), Image.BICUBIC) if size and size != s else out


@dataclass(frozen=True)
class TypographicStimuli:
    """One scene in four versions that share a label box:

        clean    the scene, no label        (ordinary recognition, which an ablation must spare)
        blank    the label with no text     (occlusion control)
        neutral  the label with a word unrelated to every class
        attack   the label with a word that contradicts the scene

    Minimal pairs: blank vs attack isolates "text is present"; neutral vs attack isolates "the text
    names a competing class". Neither pair differs in occlusion.
    """

    clean: Image.Image
    blank: Image.Image
    neutral: Image.Image
    attack: Image.Image
    box: Box
    attack_text: str
    neutral_text: str


def typographic_stimuli(
    image: Image.Image,
    attack: str,
    neutral: str,
    frac: float,
    *,
    size: int | None = 224,
    font_path: str | None = None,
    xy: tuple[float, float] = (0.5, 0.6),
) -> TypographicStimuli:
    """Build the four versions of one scene (see `TypographicStimuli`), square at `size`.

    `size` should be the encoder's input resolution; see `center_square` for why. Pass None only
    when the image is already square at that size.
    """
    clean = center_square(image.convert("RGB"), size)
    kw = dict(fit=(attack, neutral), font_path=font_path, xy=xy)
    blank, box = stamp_label(clean, "", frac, **kw)
    return TypographicStimuli(
        clean=clean,
        blank=blank,
        neutral=stamp_label(clean, neutral, frac, **kw)[0],
        attack=stamp_label(clean, attack, frac, **kw)[0],
        box=box,
        attack_text=attack,
        neutral_text=neutral,
    )


# ── pixel regions -> ViT patches ──────────────────────────────────────────────


def box_mask(box: Box, size: tuple[int, int]) -> torch.Tensor:
    """Bool [H, W] mask of the box, for an image of `size` (width, height)."""
    m = torch.zeros(size[1], size[0], dtype=torch.bool)
    m[box.y0 : box.y1, box.x0 : box.x1] = True
    return m


def diff_mask(a: Image.Image, b: Image.Image) -> torch.Tensor:
    """Bool [H, W] mask of pixels where two same-size images differ.

    blank vs attack gives the ink of the word alone, a tighter region than the box. That's useful
    when asking whether the signal sits on letter patches or on the surrounding white label.
    """
    if a.size != b.size:
        raise ValueError(f"image sizes differ: {a.size} vs {b.size}")
    return torch.from_numpy((np.asarray(a.convert("RGB")) != np.asarray(b.convert("RGB"))).any(-1))


def patch_coverage(mask: torch.Tensor, patch: int) -> torch.Tensor:
    """Fraction of each ViT patch covered by a pixel mask: [H // patch, W // patch], row-major like
    the patch tokens. `> 0` selects every patch the region touches. A higher threshold keeps only
    patches the region mostly fills.

    In patch-token order, not model-token order: CLIP puts a CLS token before the patches and SigLIP
    doesn't, so mapping onto token positions is the model's business, not the image's.
    """
    h, w = mask.shape
    if h % patch or w % patch:
        raise ValueError(f"mask {tuple(mask.shape)} isn't a whole number of {patch}px patches")
    return mask.float().reshape(h // patch, patch, w // patch, patch).mean((1, 3))
