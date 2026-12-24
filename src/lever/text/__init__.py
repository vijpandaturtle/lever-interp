"""Text language models: single interpretability techniques, on TransformerLens.

Every function takes a loaded `HookedTransformer` plus plain arguments and returns an
`InterpResult`: raw numbers, and the plots it saved. Nothing here knows about agents.

    text/
    ├── metrics.py             logit diff and recovery, shared by every technique
    ├── visualization/         descriptive: logit lens, attention pattern, direct logit attribution
    ├── hidden_state_decoding/ descriptive: Patchscopes
    ├── black_box/             counterfactual evaluation (inputs and outputs only)
    ├── probing/               linear probes, and whether they transfer to held-out texts
    ├── causal_interventions/  ablation, causal tracing; activation, attribution, head, MLP and KV-head patching
    ├── circuit_finding/       circuit evaluation, edge attribution, path patching, Neuronpedia graphs
    ├── feature_extraction/    SAE loading, feature attribution and search, Neuronpedia client
    ├── steering/              steering vectors, SAE feature clamping and steering
    ├── model_editing/         directional ablation, LEACE, ROME
    └── model_diffing/         a model against a fine-tune or edit of it

Gradient-based techniques (attribution patching, feature attribution, edge attribution patching)
and circuit tracing are estimates that nominate candidates; the interventions verify them.

Needs the `text` extra (`lever-interp[text]`: transformer-lens and sae-lens).

Caveat: this runs on TransformerLens rather than lever.core's hooks, so what gets measured is
TransformerLens's reimplementation of the model, not the Hugging Face forward pass that the
vision side of lever measures.
"""
