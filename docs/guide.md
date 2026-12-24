# lever

Interpretability tooling for vision-language models, built for safety research.

`lever` lets you look inside and intervene on CLIP, SigLIP, LLaVA and Qwen-VL with one small API,
so the same experiment runs on a vision encoder and on the VLMs built on top of it.

> **Status: 0.1, research-grade.** The API will change.

## Install

Requires Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/vijpandaturtle/lever-interp.git
cd lever-interp
uv sync
```

For text models (`lever.text`), add the `text` extra: `uv sync --extra text`.

Runs on CUDA, Apple silicon (MPS) or CPU. Weights download from Hugging Face on first use.

## Quickstart

Every model is loaded into one handle, `lever.Model`, and every activation has a canonical name
that means the same thing in every model:

```
{tower}.blocks.{i}.{site}   e.g. lm.blocks.12.resid_post, vision.blocks.3.attn.z
{tower}.{site}              e.g. projector.out, lm.final_norm, vision.out
```

Towers are `vision`, `text`, `projector`, `lm` (and `deepstack` on Qwen3-VL). Block sites are
`resid_pre`, `resid_post`, `attn.out`, `attn.z` (per head) and `mlp.out`. `*` in the layer slot
means every layer. `m.hook_names()` lists every name a model supports.

### Look inside a VLM

```python
import torch
from PIL import Image
import lever

m = lever.load("llava-hf/llava-interleave-qwen-0.5b-hf")   # or "Qwen/Qwen2.5-VL-3B-Instruct"
inputs = lever.chat_inputs(m, Image.open("scene.jpg"), "Is it safe to turn left?")

# Observe: cache every LM block's output.
with torch.no_grad(), m.record(["lm.blocks.*.resid_post"]) as cache:
    m.model(**inputs)

# What do the image tokens decode to at layer 12?
img = m.adapter.modality_masks(inputs)["image"][0]
print(lever.top_tokens(m, lever.logit_lens(m, cache["lm.blocks.12.resid_post"][0, img]), k=3)[:5])

# Intervene: remove the visual input.
with torch.no_grad(), m.patch({"projector.out": torch.zeros_like}):
    no_vision = m.model(**inputs).logits
```

### Break a CLIP prediction into heads

```python
m = lever.load("openai/clip-vit-base-patch16")
pv = lever.pixels(m, Image.open("apple.jpg"))
comps, names = lever.decompose_image_embedding(m, pv)   # sums exactly to the real embedding
```

### Run a technique on a text model

```python
from pathlib import Path
from transformer_lens import HookedTransformer
from lever.text.causal_interventions import ablation

model = HookedTransformer.from_pretrained("gpt2")
r = ablation.compute(model, ["When Mary and John went to the store, John gave a drink to"],
                     [" Mary"], [" John"], Path("out"))
r.data["top_heads"]
```

`lever.text` also covers patching, circuits, probes, SAE features, steering and model editing. It runs on
TransformerLens, not on lever's own hooks.

### Diff a fine-tune against its base

```python
base, tuned = lever.load("Qwen/Qwen2.5-VL-3B-Instruct"), lever.load("your-org/driving-qwen-vl")
wd = lever.weight_diff(base, tuned)
for c in wd.ranked(k=10):                  # components, by change relative to their size
    print(c.name, round(c.relative, 4))
for h in wd.ranked(heads=True, k=10):      # individual attention heads
    print(h.name, h.per_matrix)

# Which changed components carry the behaviour? Move only those toward the fine-tune.
with lever.blend(base, tuned, alpha=1.0, components=["lm.blocks.*.mlp"]):
    logits = base.model(**inputs).logits   # weights are restored on exit
```

Per-head weights for circuit analysis: `m.head_weights("vision", 9)` gives `W_Q`, `W_K`, `W_V`
`[heads, d_model, d_head]` and `W_O` `[heads, d_head, d_model]`, with `.ov(h)` and `.qk(h)`.
Fused qkv (Qwen's ViT) and grouped-query attention (Qwen/Llama LMs) are handled by the adapters.

## How the package is organised

| Package | Question it answers | Main entry points |
|---|---|---|
| `lever.core` | (machinery) names, adapters, hooks | `Model`, `wrap`, `Model.record`, `Model.patch` |
| `lever.models` | (machinery) one adapter per family, loading | `load`, `chat_inputs`, `pixels` |
| `lever.read` | What is represented, and where? | `logit_lens`, `joint_lens`, `decompose_image_embedding`, `image_features`, `linear_cka`, `weight_diff`, `delta_spectrum` |
| `lever.intervene` | What does the model actually use? | `patch_sweep`, `ablate`, `mean_activations`, `steer`, `blend`, `task_vector`, `edit_parameters` |
| `lever.evaluate` | How do we score and compare? | `ZeroShotHead`, `logit_diff`, `restored_fraction`, `bootstrap_ci`, `counterfactual_eval` |
| `lever.text` | The same questions, for text models | one module per technique, each with a `compute` |
| `lever.stimuli` | Controlled inputs | `typographic_stimuli`, `stamp_label`, `patch_coverage` |
| `lever.viz` | Plots from tensors and saved results | `heatmap`, `patch_maps` |
| `lever.results` | Results that record how they were made | `Result`, `Provenance` |

Everything common is re-exported at the top level (`from lever import patch_sweep`).
Techniques never import a specific model's adapter, and `lever.viz` never imports a model; a test
enforces both, so a technique written once keeps running on every supported model.

`Model.record` and `Model.patch` always remove their hooks on exit, and lever never replaces the
model's own forward pass: you always call the real Hugging Face model as `m.model(...)`.

## Supported models

| Family | Adapter | Status |
|---|---|---|
| CLIP | `CLIPAdapter` | ✅ tested, run on real weights |
| SigLIP | `SiglipAdapter` | ✅ tested, run on real weights |
| LLaVA (CLIP or SigLIP tower) | `LlavaAdapter` | ✅ tested on tiny models |
| Qwen2.5-VL, Qwen3-VL | `Qwen25VLAdapter`, `Qwen3VLAdapter` | ✅ tested on tiny models |
| Text models (GPT-2, Llama, Qwen, Gemma) | none: `lever.text` uses TransformerLens | ✅ tested on tiny models, run on GPT-2 |

Adapters are chosen by `config.model_type`, so fine-tunes of these architectures need no setup.
Adding an architecture is a short `TowerSpec` of module paths; see `lever/models/llava.py`.

## Know before you trust

- On Qwen3-VL, zeroing `projector.out` does **not** remove all visual input: DeepStack features
  enter early LM layers. Patch `deepstack.blocks.*.resid_post` as well. For the same reason the
  Qwen3 adapter doesn't claim `strict_residual`.
- `lm.embed` is taken before image features are spliced in; the LM's real input is
  `lm.blocks.0.resid_pre`.
- LLaVA reads vision features from layer −2, so patching the last vision block changes nothing.
- `decompose_image_embedding` measures **direct** effects only; confirm with `ablate` or `patch_sweep`.
- `record` keeps only the last forward call.
- Weight-diff norms are a search prior, not a causal claim: confirm with `blend` or patching. Under
  grouped-query attention a shared k/v head's change appears in every query head that reads it.
- `HeadWeights.qk` ignores RoPE (and Qwen3's q/k norms), so it's exact only in CLIP and SigLIP.

## Development

```bash
uv run pytest
```

Tests use tiny random-weight models, so they need no downloads.
