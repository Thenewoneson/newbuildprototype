"""X0 batch-prefill gate (task 29): batch_prefill_x0 vs sequential_prefill.

On a tiny grafted Qwen2 (4 layers, hidden 64, 4 q-heads / 2 kv-heads, CPU)
with fresh states enabled, the single-forward batched prefill must reproduce
the token-by-token prefill: next-token logits and every final per-layer
state tensor (delta S / S_adm, ring, sinks, store contents, reservoir)
within 1e-4, with store positions and counters exactly equal. T=150 crosses
the ring window (64) and store capacity (128, so eviction runs); T=520
crosses the novelty-reservoir fill (512, so RNG replacement runs).

Prompt construction matters: gate prompts use UNIQUE token ids
(randperm over a 1024-vocab). With heavily duplicated ids, layer-0 keys are
bitwise-identical across positions, so novelty ~= 0 and admission/eviction
scores form fp-scale ties — the discrete store decisions then legitimately
differ between the two evaluation orders (batched GEMM vs per-token GEMV
differ at ~1e-7). That is a property of the discrete admission rule, not of
batching; test_batch_prefill_repeated_tokens_property pins what we guarantee
there (finite, bounded, self-consistent, decode continues) instead of a
1e-4 state match. Plus a smoke that generate_traced works after a batched
prefill (X0 mode).
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from palimpsest.common import set_seed
from palimpsest.decode_driver import (
    batch_prefill_x0, generate_traced, sequential_prefill,
)
from palimpsest.operators.decode import STORE_K
from palimpsest.operators.fitting import GatedDeltaFitter
from palimpsest.operators.graft import graft_model
from palimpsest.operators.train_composite import SharpParams

TOL = 1e-4
VOCAB = 1024


def _tiny_model(seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    set_seed(seed)
    cfg = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    model, _ = graft_model(model, fits_dir=None)
    for layer in model.model.layers:
        layer.self_attn.gate.fill_(1.0)
    return model


def _fresh_states(model, store_enabled, with_sharp=True):
    """Fresh LayerStates with a distinct read fitter (read != admission) and
    randomized sharp reads — deterministic per layer so both prefills see
    identical parameters."""
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        attn.enable_stateful(store_enabled=store_enabled)
        g = torch.Generator().manual_seed(100 + i)
        rf = GatedDeltaFitter(attn.n_q, attn.n_kv, attn.d_h, attn.gate.device)
        with torch.no_grad():
            for p in rf.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=g))
        attn.state.read_fitter = rf
        if with_sharp:
            sp = SharpParams(attn.n_q, attn.d_h, attn.gate.device)
            with torch.no_grad():
                sp.eta.add_(0.2 * torch.randn(sp.eta.shape, generator=g))
                sp.w_mass.add_(0.1 * torch.randn(sp.w_mass.shape, generator=g))
                sp.b_mass.add_(0.5 * torch.randn(sp.b_mass.shape, generator=g))
            attn.state.sharp = sp


def _snapshot(state):
    return {
        "S": state.S.clone(), "S_adm": state.S_adm.clone(),
        "ring_k": state.ring_k.clone(), "ring_v": state.ring_v.clone(),
        "sink_k": state.sink_k.clone(), "sink_v": state.sink_v.clone(),
        "store_k": state.store_k.clone(), "store_v": state.store_v.clone(),
        "store_score": state.store_score.clone(),
        "store_pos": state.store_pos.clone(),
        "res_k": state.res_k.clone(),
        "t": state.t, "ring_len": state.ring_len,
        "ring_ptr": state.ring_ptr, "res_n": state.res_n,
    }


@torch.no_grad()
def _compare_prefills(model, ids, store_enabled, with_sharp=True):
    _fresh_states(model, store_enabled, with_sharp)
    pos_s, logits_s = sequential_prefill(model, ids)
    snap_s = [_snapshot(l.self_attn.state) for l in model.model.layers]
    _fresh_states(model, store_enabled, with_sharp)
    pos_b, logits_b = batch_prefill_x0(model, ids)
    snap_b = [_snapshot(l.self_attn.state) for l in model.model.layers]

    assert pos_s == pos_b == ids.shape[1]
    dev = (logits_s - logits_b).abs().max().item()
    print(f"logits max dev {dev:.3e}")
    assert dev <= TOL, f"next-token logits dev {dev}"
    for i, (a, b) in enumerate(zip(snap_s, snap_b)):
        for key in ("t", "ring_len", "ring_ptr", "res_n"):
            assert a[key] == b[key], f"L{i} {key}: {a[key]} vs {b[key]}"
        assert torch.equal(a["store_pos"], b["store_pos"]), f"L{i} store_pos diverged"
        for key in ("S", "S_adm", "ring_k", "ring_v", "sink_k", "sink_v",
                    "store_k", "store_v", "store_score", "res_k"):
            d = (a[key] - b[key]).abs().max().item()
            print(f"L{i} {key} max dev {d:.3e}")
            assert d <= TOL, f"L{i} {key} dev {d}"


@torch.no_grad()
def test_batch_prefill_matches_sequential_store_on():
    """T=150: ring wrap + sink dedupe + store eviction, sharp reads."""
    model = _tiny_model()
    ids = torch.randperm(VOCAB)[:150][None]
    _compare_prefills(model, ids, store_enabled=True)


@torch.no_grad()
def test_batch_prefill_matches_sequential_store_off():
    """T=150, store disabled and sharp=None (plain subset softmax)."""
    model = _tiny_model()
    ids = torch.randperm(VOCAB)[:150][None]
    _compare_prefills(model, ids, store_enabled=False, with_sharp=False)


@torch.no_grad()
def test_batch_prefill_matches_sequential_reservoir_rng():
    """T=520: reservoir RNG replacement must draw identically in both paths."""
    model = _tiny_model()
    ids = torch.randperm(VOCAB)[:520][None]
    _compare_prefills(model, ids, store_enabled=True)


@torch.no_grad()
def test_batch_prefill_short_prompt():
    """T=8 (sinks only, empty store) and the T=1 fallback."""
    model = _tiny_model()
    ids = torch.randperm(VOCAB)[:8][None]
    _compare_prefills(model, ids, store_enabled=True)
    _fresh_states(model, True)
    pos1, logits1 = sequential_prefill(model, ids[:, :1])
    _fresh_states(model, True)
    pos2, logits2 = batch_prefill_x0(model, ids[:, :1])
    assert pos1 == pos2 == 1
    assert torch.equal(logits1, logits2)


@torch.no_grad()
def test_batch_prefill_repeated_tokens_property():
    """Duplicate-heavy prompt: novelty~=0 score ties make store admission
    fp-ill-conditioned, so no cross-path state match is claimed. What must
    hold: finite logits, bounded self-consistent state, decode continues."""
    model = _tiny_model()
    ids = torch.randint(0, 32, (1, 150))  # heavy duplication on purpose
    _fresh_states(model, store_enabled=True)
    pos, logits = batch_prefill_x0(model, ids)
    assert pos == 150
    assert torch.isfinite(logits).all()
    for layer in model.model.layers:
        st = layer.self_attn.state
        assert st.t == 150
        assert int((st.store_pos >= 0).sum()) <= 2 * STORE_K
        live = st.store_pos >= 0
        assert (st.store_pos[live] < 150).all()  # no acausal slots
    # one greedy step from the batched-prefill state works
    nxt = logits[:, -1].argmax(-1, keepdim=True)
    p = torch.tensor([pos])
    out = model(nxt, use_cache=False, cache_position=p, position_ids=p[None])
    assert torch.isfinite(out.logits).all()
    assert model.model.layers[0].self_attn.state.t == 151


@torch.no_grad()
def test_generate_traced_after_batch_prefill():
    """Smoke: X0 greedy decode (int cache) works after a batched prefill."""
    model = _tiny_model()
    from transformers import Qwen2Config, Qwen2ForCausalLM

    set_seed(1)
    teacher = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=1024)).eval()
    ids = torch.randint(0, VOCAB, (1, 40))
    _fresh_states(model, store_enabled=True)
    pos, logits = batch_prefill_x0(model, ids)
    n_new = 8
    tr = generate_traced(model, teacher, ids, n_new, pos, logits)
    assert len(tr["tokens"]) == n_new
    assert bool(torch.isfinite(torch.tensor(tr["kl"])).all())
    for layer in model.model.layers:
        assert layer.self_attn.state.t == ids.shape[1] + n_new
