"""Mechanics of the lever.text techniques, on tiny random models.

Every test here holds for any weights, so it runs in seconds and needs no
download. Where a technique has an exact answer on a model simple enough,
it's checked against it: on a one-layer attention-only model with no
LayerNorm the logit diff is linear in each head's output, so attribution
patching must equal real patching exactly.

Skipped when the `text` extra isn't installed.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformer_lens")

from transformer_lens import HookedTransformer, HookedTransformerConfig  # noqa: E402

from lever.text._helpers import parse_head, top_heads  # noqa: E402
from lever.text.black_box import counterfactual  # noqa: E402
from lever.text.causal_interventions import (  # noqa: E402
    ablation, attribution_patching, head_patching,
)
from lever.text.circuit_finding import (  # noqa: E402
    circuit_tracing, edge_attribution_patching, path_patching,
)
from lever.text.circuit_finding._edges import parse_edge  # noqa: E402
from lever.text.feature_extraction import feature_attribution, neuronpedia  # noqa: E402
from lever.text.metrics import logit_diff, recovery  # noqa: E402
from lever.text.model_editing import directional_ablation  # noqa: E402
from lever.text.probing import linear_probe  # noqa: E402
from lever.text.steering import feature_clamping, steering_vector  # noqa: E402
from lever.text.causal_interventions import causal_tracing, mlp_patching  # noqa: E402
from lever.text.model_diffing import diff  # noqa: E402
from lever.text.model_editing import leace, rome  # noqa: E402
from lever.text.probing import transfer  # noqa: E402

PROMPTS   = ["When Mary and John went to the store, John gave a drink to",
             "When Alice and Bob went to the park, Bob handed a book to"]
CORRUPTED = ["When Mary and John went to the store, Mary gave a drink to",
             "When Alice and Bob went to the park, Alice handed a book to"]
POS, NEG  = [" Mary", " Alice"], [" John", " Bob"]


def _model(**overrides) -> HookedTransformer:
    cfg = dict(n_layers=2, d_model=32, d_head=8, n_heads=4, d_mlp=64, n_ctx=64,
               act_fn="gelu", tokenizer_name="gpt2", normalization_type="LN", seed=0)
    cfg.update(overrides)
    return HookedTransformer(HookedTransformerConfig(**cfg)).eval()


@pytest.fixture(scope="module")
def model():
    return _model()


@pytest.fixture(scope="module")
def linear_model():
    """One attention layer, no MLP, no LayerNorm: logits are linear in each head's z."""
    return _model(n_layers=1, attn_only=True, normalization_type=None)


class FakeSAE:
    """Identity 'SAE' on resid_pre of layer 1: features are the residual coordinates."""

    class _Cfg:
        class metadata:  # noqa: N801
            hook_name = "blocks.1.hook_resid_pre"
            neuronpedia_id = None

    cfg = _Cfg()

    def __init__(self, d_model: int):
        self.W_dec = torch.eye(d_model)

    def encode(self, x):
        return x


class FakeSAE0(FakeSAE):
    """The same identity 'SAE', on layer 0, for sweeping layers."""

    class _Cfg:
        class metadata:  # noqa: N801
            hook_name = "blocks.0.hook_resid_pre"
            neuronpedia_id = None

    cfg = _Cfg()


# Six aligned pairs: enough for concept_direction to hold half out.
_NAMES = [("Mary", "John"), ("Alice", "Bob"), ("Sarah", "Tom"), ("Anna", "James"),
          ("Kate", "Mark"), ("Lisa", "David")]
PAIRS_A = [f"When {a} and {b} went to the store, {b} gave a drink to" for a, b in _NAMES]
PAIRS_B = [f"When {a} and {b} went to the store, {a} gave a drink to" for a, b in _NAMES]
PAIR_POS, PAIR_NEG = [f" {a}" for a, _ in _NAMES], [f" {b}" for _, b in _NAMES]
CONCEPT_VERDICTS = {"uses_direction", "partly_uses_direction", "encoded_not_used", "not_encoded",
                    "inconclusive"}


# ── helpers and metrics ──────────────────────────────────────────────────────
def test_head_names_round_trip():
    assert parse_head("L9H9") == (9, 9)
    assert top_heads(torch.tensor([[3.0, -5.0], [1.0, 2.0]]), 2) == [("L0H0", 3.0), ("L1H1", 2.0)]
    assert top_heads(torch.tensor([[-1.0, -2.0]]), 3) == []


def test_logit_diff_reads_per_prompt_positions():
    logits = torch.zeros(2, 3, 5)
    logits[0, 1, 2], logits[1, 2, 4] = 4.0, 7.0
    out = logit_diff(logits, [2, 4], [0, 0], torch.tensor([1, 2]))
    assert out.tolist() == [4.0, 7.0]
    assert recovery(patched=1.0, corrupt=0.0, clean=2.0) == 0.5


# ── causal interventions ─────────────────────────────────────────────────────
def test_attribution_patching_is_exact_on_a_linear_model(linear_model, tmp_path):
    atp = attribution_patching.compute(linear_model, PROMPTS, CORRUPTED, POS, NEG, tmp_path)
    heads = [f"L0H{h}" for h in range(linear_model.cfg.n_heads)]
    real = head_patching.compute(linear_model, PROMPTS, CORRUPTED, POS, NEG, heads, tmp_path)
    for h, name in enumerate(heads):
        assert atp.data["head_effects"][0][h] == pytest.approx(real.data["per_head"][name], abs=1e-3)


def test_joint_patching_adds_up_on_a_linear_model(linear_model, tmp_path):
    # Heads' effects only interact through nonlinearities; with none, patching
    # them together must recover exactly the sum of patching each alone.
    heads = [f"L0H{h}" for h in range(linear_model.cfg.n_heads)]
    r = head_patching.compute(linear_model, PROMPTS, CORRUPTED, POS, NEG, heads, tmp_path)
    assert r.data["joint_recovery"] == pytest.approx(sum(r.data["per_head"].values()), abs=1e-3)


def test_eap_is_exact_for_edges_into_the_logits_of_a_linear_model(linear_model, tmp_path):
    # Logits are linear in the final residual stream here, so an edge into
    # "logits" has no nonlinearity between patch and metric.
    eap = edge_attribution_patching.compute(linear_model, PROMPTS, CORRUPTED, POS, NEG, tmp_path,
                                            top_k=1000, ig_steps=0)
    to_logits = {e: s for e, s in eap.data["top_edges"] if e.endswith("->logits")}
    real = path_patching.compute(linear_model, PROMPTS, CORRUPTED, POS, NEG, list(to_logits), tmp_path)
    assert len(to_logits) == 1 + linear_model.cfg.n_heads          # embed + every head
    for edge, score in to_logits.items():
        assert score == pytest.approx(real.data["per_edge"][edge], abs=1e-3), edge


def test_edge_tools_leave_the_model_as_they_found_it(model, tmp_path):
    before = (model.cfg.use_split_qkv_input, model.cfg.use_hook_mlp_in)
    edge_attribution_patching.compute(model, PROMPTS, CORRUPTED, POS, NEG, tmp_path, ig_steps=2)
    path_patching.compute(model, PROMPTS, CORRUPTED, POS, NEG, ["L0H1->L1H2.v"], tmp_path)
    assert (model.cfg.use_split_qkv_input, model.cfg.use_hook_mlp_in) == before


def test_edges_must_point_forward(model):
    parse_edge("L0H1->L1H2.q", model)
    parse_edge("MLP0->L1H2.k", model)
    for bad in ["L1H2->L0H1.q", "L1H2->L1H3.v", "MLP1->MLP1", "L9H9->logits"]:
        with pytest.raises(ValueError):
            parse_edge(bad, model)


def test_circuit_tracing_influence_and_error_share(monkeypatch, tmp_path):
    """A hand-built graph: embed → feature A → target, embed → error node → target.

    Influence is normalised per node, so A and the error node split the
    target's influence by their edge weights (3:1), and A passes all of its
    share on to the embedding.
    """
    nodes = [
        {"node_id": "E_1_0", "feature_type": "embedding", "layer": "E", "ctx_idx": 0, "feature": 1},
        {"node_id": "1_100005_0", "feature_type": "cross layer transcoder", "layer": "1",
         "ctx_idx": 0, "feature": 100005, "clerp": "feature A"},
        {"node_id": "err_0", "feature_type": "mlp reconstruction error", "layer": "1", "ctx_idx": 0, "feature": 0},
        {"node_id": "2_7_0", "feature_type": "logit", "layer": "2", "ctx_idx": 0, "feature": 7,
         "is_target_logit": True, "token_prob": 0.9, "clerp": 'Output " x"'},
    ]
    links = [
        {"source": "E_1_0", "target": "1_100005_0", "weight": 2.0},
        {"source": "E_1_0", "target": "err_0", "weight": 1.0},
        {"source": "1_100005_0", "target": "2_7_0", "weight": 3.0},
        {"source": "err_0", "target": "2_7_0", "weight": -1.0},
    ]
    graph = {"metadata": {"prompt": "x", "prompt_tokens": ["x"], "scan": "m"}, "nodes": nodes,
             "links": links, "source_set": None}
    monkeypatch.setattr(neuronpedia, "get_graph", lambda model_id, slug: graph)
    r = circuit_tracing.compute(tmp_path, slug="any", model_id="m", explain=False)
    (top,) = r.data["top_features"]
    assert top["explanation"] == "feature A" and top["influence"] == pytest.approx(0.75)
    # influence mass: A 0.75, error 0.25, embed 1.0 → error share 0.25 / 2.0
    assert r.data["error_influence_share"] == pytest.approx(0.125)
    assert r.data["target"] == 'Output " x"'


def test_circuit_tracing_will_not_publish_unless_told(monkeypatch, tmp_path):
    def missing(model_id, slug):
        raise neuronpedia.NeuronpediaError("not found")

    def never(*a, **k):
        raise AssertionError("generate_graph must not be called without allow_generate")

    monkeypatch.setattr(neuronpedia, "get_graph", missing)
    monkeypatch.setattr(neuronpedia, "generate_graph", never)
    with pytest.raises(neuronpedia.NeuronpediaError, match="publishes"):
        circuit_tracing.compute(tmp_path, prompt="When Mary and John went", model_id="gemma-2-2b")


def test_ablation_on_a_shortlist_matches_the_full_sweep(model, tmp_path):
    full = ablation.compute(model, PROMPTS, POS, NEG, tmp_path)
    some = ablation.compute(model, PROMPTS, POS, NEG, tmp_path, heads=["L1H2", "L0H1"])
    for layer in range(2):
        for head in range(4):
            expected = full.data["effects"][layer][head] if (layer, head) in {(1, 2), (0, 1)} else 0.0
            assert some.data["effects"][layer][head] == pytest.approx(expected, abs=1e-4)


def test_resample_ablation_from_the_same_prompts_changes_nothing(model, tmp_path):
    r = ablation.compute(model, PROMPTS, POS, NEG, tmp_path,
                         ablation_type="resample", resample_prompts=PROMPTS)
    assert torch.tensor(r.data["effects"]).abs().max().item() < 1e-4


def test_resample_needs_aligned_prompts(model, tmp_path):
    with pytest.raises(ValueError):
        ablation.compute(model, PROMPTS, POS, NEG, tmp_path, ablation_type="resample")


# ── black box, probing, steering, editing ────────────────────────────────────
def test_counterfactual_of_itself_has_no_effect(model, tmp_path):
    r = counterfactual.compute(model, PROMPTS, PROMPTS, POS, NEG, tmp_path)
    assert r.data["mean_effect"] == pytest.approx(0.0, abs=1e-5)


def test_probe_fits_separable_data():
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(40, 16, generator=gen)
    y = (x[:, 0] > 0).float()
    pred = linear_probe._fit_predict(x, y, x, weight_decay=1e-3)
    assert (pred.float() == y).float().mean().item() >= 0.95


def test_probe_reports_a_shuffled_label_control(model, tmp_path):
    r = linear_probe.compute(model, PROMPTS + CORRUPTED, CORRUPTED + PROMPTS, tmp_path, n_shuffles=2)
    assert 0.0 <= r.data["shuffled_accuracy"] <= 1.0
    assert linear_probe.compute(model, PROMPTS, CORRUPTED, tmp_path, n_shuffles=0).data[
        "shuffled_accuracy"] is None


def test_steering_controls(model, tmp_path):
    direction = torch.randn(model.cfg.d_model).tolist()
    r = steering_vector.compute(model, PROMPTS, POS, NEG, direction, 0, tmp_path, alphas=[-1.0, 0.0, 1.0])
    assert r.data["random_abs_slope"] >= 0 and r.data["control_loss_alpha"] == -1.0
    # With no push at all, the loss check has nothing to change.
    still = steering_vector.compute(model, PROMPTS, POS, NEG, direction, 0, tmp_path, alphas=[0.0, 0.0])
    assert still.data["control_loss_after"] == pytest.approx(still.data["control_loss_before"])


def test_directional_ablation_removes_the_component(model):
    unit = torch.nn.functional.normalize(torch.randn(model.cfg.d_model), dim=0)
    (name, project_out), *_ = directional_ablation._hooks(model, unit)
    x = torch.randn(2, 5, model.cfg.d_model)
    assert (project_out(x, None) @ unit).abs().max().item() < 1e-5


def test_removing_a_zero_effect_direction_reports_nothing_removed(model, tmp_path):
    r = directional_ablation.compute(
        model, PROMPTS, POS, NEG, torch.randn(model.cfg.d_model).tolist(), tmp_path,
        counterfactual_prompts=PROMPTS, n_random=1)
    assert r.data["fraction_removed"] == 0.0     # gap is 0, so nothing to remove


# ── features ─────────────────────────────────────────────────────────────────
def test_feature_attribution_sums_to_gradient_times_input(model, tmp_path):
    """With an identity SAE, Σ_f act_f · grad_f is grad · resid over real tokens."""
    sae = FakeSAE(model.cfg.d_model)
    r = feature_attribution.compute(model, sae, PROMPTS, POS, NEG, tmp_path, explain=False)
    saved = {}
    tokens = model.to_tokens(PROMPTS)

    def root(act, hook):
        return act.detach().requires_grad_(True)

    def keep(act, hook):
        saved["r"] = act
        return act

    from lever.text.metrics import last_positions
    pos = last_positions(model, PROMPTS)
    with torch.enable_grad(), model.hooks([("hook_embed", root), (sae.cfg.metadata.hook_name, keep)]):
        m = logit_diff(model(tokens), [model.to_single_token(t) for t in POS],
                       [model.to_single_token(t) for t in NEG], pos).mean()
        (g,) = torch.autograd.grad(m, saved["r"])
    mask = (torch.arange(tokens.shape[1])[None] <= pos[:, None]).float()[..., None]
    expected = (saved["r"].detach() * g * mask).sum().item()
    assert r.data["total_attribution"] == pytest.approx(expected, abs=1e-3)


def test_feature_clamping_to_current_value_is_a_no_op(model, tmp_path):
    sae = FakeSAE(model.cfg.d_model)

    class Shifted(FakeSAE):
        def encode(self, x):           # every feature reads 1.0 ...
            return torch.ones_like(x)

    # ... so clamping to 1.0 changes nothing.
    r = feature_clamping.compute(model, Shifted(model.cfg.d_model), PROMPTS, POS, NEG,
                                 [0, 3], tmp_path, value=1.0, n_random=0)
    assert r.data["joint_change"] == pytest.approx(0.0, abs=1e-5)
    r = feature_clamping.compute(model, sae, PROMPTS, POS, NEG, [0, 3], tmp_path, n_random=2)
    assert set(r.data["per_feature_change"]) == {"0", "3"}


def test_neuronpedia_client_parses_and_caches(monkeypatch, tmp_path):
    monkeypatch.setenv("LEVER_NEURONPEDIA_CACHE", str(tmp_path))
    calls = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"explanations": [{"description": " names "}], "pos_str": ["a"], ' \
                   b'"neg_str": ["b"], "maxActApprox": 3.0}'

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        return Resp()

    monkeypatch.setattr(neuronpedia.urllib.request, "urlopen", fake_urlopen)
    f = neuronpedia.get_feature("gpt2-small/8-res-jb", 658)
    assert f["explanation"] == "names" and f["promotes"] == ["a"]
    assert f["url"] == "https://www.neuronpedia.org/gpt2-small/8-res-jb/658"
    neuronpedia.get_feature("gpt2-small/8-res-jb", 658)
    assert len(calls) == 1      # second call served from the cache


# ── tools behind the newer pathways ──────────────────────────────────────────
FACTS = ["The Eiffel Tower is located in the city of", "The Colosseum is located in the city of"]
SUBJECTS = ["The Eiffel Tower", "The Colosseum"]
ANSWERS, NEW = [" Paris", " Rome"], [" London", " Berlin"]


def test_restoring_the_final_residual_restores_everything(model, tmp_path):
    """Restoring the clean last-layer residual at the final token is the clean run's output."""
    r = causal_tracing.compute(model, FACTS, SUBJECTS, ANSWERS, tmp_path, n_noise=2)
    final = r.data["groups"].index("final")
    assert r.data["effects"]["resid"][model.cfg.n_layers - 1][final] == pytest.approx(1.0, abs=1e-4)


def test_subject_span_finds_the_subject_tokens(model):
    start, end = causal_tracing.subject_span(model, FACTS[0], SUBJECTS[0])
    assert model.to_string(model.to_tokens(FACTS[0])[0, start:end]) == SUBJECTS[0]


def test_rome_update_is_rank_one_and_restored(model):
    # Layer 0: an edit at the last layer can't reach the answer (nothing reads it after), so it's zero.
    before = model.blocks[0].mlp.W_out.detach().clone()
    update = rome.edit_weights(model, 0, FACTS[0], SUBJECTS[0], NEW[0], steps=3)
    assert torch.linalg.matrix_rank(update.float()).item() == 1
    with rome.applied(model, 0, update):
        assert not torch.equal(model.blocks[0].mlp.W_out, before)
    assert torch.equal(model.blocks[0].mlp.W_out, before)


def test_rome_scores_have_the_documented_shape(model, tmp_path):
    r = rome.compute(model, FACTS, SUBJECTS, ANSWERS, NEW, 0, tmp_path, paraphrase_prompts=FACTS)
    assert set(r.data) >= {"efficacy", "paraphrase", "score", "per_fact"}
    assert 0 <= r.data["score"] <= 1


def test_leace_leaves_no_linear_correlation_with_the_label():
    """Cov(x', z) = 0 exactly, shrinkage or not: what makes the attribute linearly unreadable."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(20, 8, generator=gen)
    z = (torch.arange(20) % 2).float()
    x[:, 0] += 3 * z
    mu, p = leace.fit(x, z, shrinkage=0.5)
    erased = x - (x - mu) @ p.T
    cov = (erased - erased.mean(0)).T @ (z - z.mean()) / len(z)
    assert cov.abs().max().item() < 1e-4


def test_baked_weights_match_the_hooks(model):
    direction = torch.randn(model.cfg.d_model).tolist()
    tokens = model.to_tokens(PROMPTS)
    unit = torch.tensor(direction) / torch.tensor(direction).norm()
    with torch.no_grad(), model.hooks(fwd_hooks=directional_ablation._hooks(model, unit)):
        hooked = model(tokens)
    with torch.no_grad(), directional_ablation.orthogonalized(model, direction):
        baked = model(tokens)
    assert torch.allclose(hooked, baked, atol=1e-4)


def test_probe_transfer_reports_its_baselines(model, tmp_path):
    a = ["I love this", "This is great", "Wonderful day", "So happy now"]
    b = ["I hate this", "This is awful", "Terrible day", "So sad now"]
    r = transfer.compute(model, a, b, a[:2], b[:2], tmp_path, n_shuffles=2)
    for key in ("test_accuracy", "shuffled_accuracy", "embedding_accuracy", "text_baseline_accuracy"):
        assert 0.0 <= r.data[key] <= 1.0


def test_a_model_matches_itself(model, tmp_path):
    assert diff.compute(model, model, PROMPTS, tmp_path).data["mean_kl"] == pytest.approx(0.0, abs=1e-6)


def test_a_change_planted_in_one_block_is_found_there(model, tmp_path):
    import copy
    other = copy.deepcopy(model)
    with torch.no_grad():
        other.blocks[1].mlp.W_out.add_(torch.randn_like(other.blocks[1].mlp.W_out))
    closed = diff.compute(model, other, PROMPTS, tmp_path).data["kl_closed_by_component"]
    assert max(closed, key=closed.get) == "block1" and closed["block1"] == pytest.approx(1.0, abs=1e-4)


def test_mlp_patching_with_no_gap_recovers_nothing(model, tmp_path):
    r = mlp_patching.compute(model, PROMPTS, PROMPTS, POS, NEG, tmp_path)
    assert r.data["per_layer"] == {"0": 0.0, "1": 0.0}     # clean == corrupt: no gap to recover
