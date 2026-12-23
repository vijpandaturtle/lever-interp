"""VLM 01 — What do image tokens "mean" as they flow through the LM? (LLaVA and Qwen-VL)

Logit-lens every image-token position at every LM layer. Two outputs:
  1. top-k decoded tokens per image patch at selected layers (JSON), and
  2. for each concept word (e.g. "car", "pedestrian", "red"), a spatial heatmap of
     P(concept) over the image-token grid, per layer (PNG).

Prior work (Neo et al. 2024, "Towards Interpreting Visual Information Processing in VLMs")
finds object-specific image tokens decode to the object's name in middle-late layers.
Run it on LLaVA first, then Qwen-VL, then the driving fine-tune: do the same layers light up?

    uv run python experiments/vlm/01_image_token_logit_lens.py --image scene.jpg --concepts car pedestrian truck
    uv run python experiments/vlm/01_image_token_logit_lens.py --image scene.jpg --model Qwen/Qwen2.5-VL-3B-Instruct
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

import lever
from lever.viz import patch_maps


def concept_token_ids(m, word: str) -> int:
    """Map a concept word to the single vocab id the lens is scored on.

    Leading space: BPE vocabularies encode mid-sentence words with it, and that's the variant a model
    would actually predict. Only the first sub-token is used, so multi-token words ("pedestrian"
    may split) are approximated. Check `top_tokens.json` before trusting a flat heatmap.
    """
    return m.processor.tokenizer.encode(" " + word, add_special_tokens=False)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--prompt", default="Describe the driving scene.")
    p.add_argument("--model", default="llava-hf/llava-interleave-qwen-0.5b-hf")
    p.add_argument("--concepts", nargs="+", default=["car", "road", "person"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    out = Path(args.out or f"outputs/vlm_01_logit_lens/{args.model.split('/')[-1]}")
    out.mkdir(parents=True, exist_ok=True)
    m = lever.load(args.model)
    inputs = lever.chat_inputs(m, Image.open(args.image).convert("RGB"), args.prompt)
    n_layers = m.n_layers("lm")

    with torch.no_grad(), m.record(["lm.blocks.*.resid_post"]) as cache:
        m.model(**inputs)

    mask = m.adapter.modality_masks(inputs)["image"][0]
    gh, gw = m.adapter.image_grid(inputs)
    concept_ids = {c: concept_token_ids(m, c) for c in args.concepts}

    tops = {}
    concept_maps = {c: [] for c in args.concepts}  # [layer] -> [gh, gw]
    for i in range(n_layers):
        lp = lever.logit_lens(m, cache[f"lm.blocks.{i}.resid_post"][0, mask])  # [n_img, vocab]
        if i % 4 == 0 or i == n_layers - 1:
            tops[i] = lever.top_tokens(m, lp, args.k)
        for c, tid in concept_ids.items():
            concept_maps[c].append(lp[:, tid].exp().reshape(gh, gw).cpu())

    (out / "top_tokens.json").write_text(json.dumps({"grid": [gh, gw], "layers": tops}, ensure_ascii=False, indent=1))

    # Most common top-1 token over image patches, per layer — quick read of where semantics emerge.
    for i, rows in tops.items():
        firsts = [r[0][0] for r in rows]
        common = sorted(set(firsts), key=firsts.count, reverse=True)[:8]
        print(f"layer {i:>2}: " + ", ".join(f"{t!r}×{firsts.count(t)}" for t in common))

    image = Image.open(args.image).convert("RGB")
    show = [l for l in range(n_layers) if l % max(1, n_layers // 6) == 0][:6] + [n_layers - 1]
    for c, maps in concept_maps.items():
        fig = patch_maps([maps[l] for l in show], [f"L{l} P({c!r})" for l in show], image=image)
        fig.savefig(out / f"concept_{c.replace(' ', '_')}.png", dpi=120)
        plt.close(fig)
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
