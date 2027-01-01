"""Tests for Stage-H components: mergeable LoRA, SharpParams tier biases,
on-policy vectorized store admission, bmm delta scan, and GPTQ act-order/embed_bits."""

from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from palimpsest.common import set_seed
from palimpsest.decode_driver import batch_prefill_x0, sequential_prefill
from palimpsest.operators.fitting import GatedDeltaFitter
from palimpsest.operators.gptq import (
    DAMPING,
    GROUP,
    gptq_quantize_linear,
    hessian_capture,
    int4_group_fakequant,
    int8_row_fakequant,
    quantize_model,
)
from palimpsest.operators.graft import graft_model
from palimpsest.operators.lora import (
    LoRALinear,
    apply_backbone_patch,
    attach_lora,
    lora_disabled,
    merge_lora,
    save_backbone_patch,
)
from palimpsest.operators.train_composite import SharpParams, online_store_idx


def _tiny_qwen(seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    set_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(cfg).eval()


def test_lora_zero_init_merge_and_patch_roundtrip(tmp_path):
    base_model = _tiny_qwen(seed=0)
    ids = torch.randint(0, 256, (1, 16))
    with torch.no_grad():
        ref_logits = base_model(ids).logits.clone()

    params = attach_lora(base_model, r=4, alpha=8.0, unfreeze_norms=True)
    assert len(params) > 0
    # Step-0 zero-init must match base model bitwise/1e-6
    with torch.no_grad():
        zero_logits = base_model(ids).logits
    assert (zero_logits - ref_logits).abs().max().item() < 1e-6

    # Perturb LoRA B & norms
    set_seed(42)
    with torch.no_grad():
        for m in base_model.modules():
            if isinstance(m, LoRALinear):
                m.B.normal_(std=0.05)
        base_model.model.norm.weight.mul_(1.05)
        adapted_logits = base_model(ids).logits.clone()
        with lora_disabled(base_model):
            disabled_logits = base_model(ids).logits
    assert (adapted_logits - ref_logits).abs().max().item() > 1e-3
    assert (disabled_logits - adapted_logits).abs().max().item() > 1e-3

    # Save patch and verify merge_lora matches pre-merge forward exactly
    patch_path = tmp_path / "patch.pt"
    save_backbone_patch(base_model, patch_path, r=4, alpha=8.0)
    n_merged = merge_lora(base_model)
    assert n_merged == 3 * 7
    assert not any(isinstance(m, LoRALinear) for m in base_model.modules())
    with torch.no_grad():
        merged_logits = base_model(ids).logits
    assert (merged_logits - adapted_logits).abs().max().item() < 1e-5

    # Reload fresh model + apply_backbone_patch(merge=True) must match merged_logits
    fresh = _tiny_qwen(seed=0)
    apply_backbone_patch(fresh, patch_path, merge=True)
    with torch.no_grad():
        reloaded_logits = fresh(ids).logits
    assert (reloaded_logits - merged_logits).abs().max().item() < 1e-5


def test_sharp_tier_biases_legacy_load_and_serial_batch_equiv():
    set_seed(1)
    sp = SharpParams(n_q=4, d_h=16, device=torch.device("cpu"))
    legacy_sd = {
        "eta": torch.full((4,), 1.2),
        "w_mass": torch.randn(4, 16) * 0.1,
        "b_mass": torch.full((4,), 3.0),
    }
    sp.load_state_dict(legacy_sd, strict=True)
    assert torch.equal(sp.b_sink, torch.zeros(4))
    assert torch.equal(sp.b_store, torch.zeros(4))

    # Serial vs batched prefill equivalence with NON-ZERO b_sink & b_store
    model = _tiny_qwen(seed=2)
    model, _ = graft_model(model, fits_dir=None)
    for l in model.model.layers:
        l.self_attn.gate.fill_(1.0)

    def setup():
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            attn.enable_stateful(store_enabled=True)
            g = torch.Generator().manual_seed(50 + i)
            rf = GatedDeltaFitter(attn.n_q, attn.n_kv, attn.d_h, attn.gate.device)
            with torch.no_grad():
                for p in rf.parameters():
                    p.add_(0.05 * torch.randn(p.shape, generator=g))
            attn.state.read_fitter = rf
            s = SharpParams(attn.n_q, attn.d_h, attn.gate.device)
            with torch.no_grad():
                s.eta.add_(0.2 * torch.randn(s.eta.shape, generator=g))
                s.w_mass.add_(0.1 * torch.randn(s.w_mass.shape, generator=g))
                s.b_mass.add_(0.5 * torch.randn(s.b_mass.shape, generator=g))
                s.b_sink.copy_(torch.randn(s.b_sink.shape, generator=g) * 0.8)
                s.b_store.copy_(torch.randn(s.b_store.shape, generator=g) * 0.8)
            attn.state.sharp = s

    ids = torch.randperm(256)[:150][None]
    with torch.no_grad():
        setup()
        _, logits_s = sequential_prefill(model, ids)
        setup()
        _, logits_b = batch_prefill_x0(model, ids)
    dev = (logits_s - logits_b).abs().max().item()
    assert dev < 1e-4, f"tier-bias serial vs batch dev {dev}"


def test_online_store_idx_matches_reference():
    set_seed(3)
    n_q, n_kv, d_h, T, K = 4, 2, 16, 40, 8
    fitter = GatedDeltaFitter(n_q, n_kv, d_h, torch.device("cpu"))
    k_raw = torch.randn(1, n_kv, T, d_h)
    v = torch.randn(1, n_kv, T, d_h)
    got = online_store_idx(fitter, k_raw, v, K=K)[0]  # (G, T, K)

    # Reference causal admission trace & prefix top-k (self-contained, no legacy script dependency)
    with torch.no_grad():
        S = torch.zeros(n_kv, d_h, d_h)
        phi_k = torch.nn.functional.normalize(torch.einsum("bgtd,gde->bgte", k_raw, fitter.w_k), dim=-1)
        gamma, beta = fitter.gates(k_raw)
        inn = torch.zeros(n_kv, T)
        for t in range(T):
            pk = phi_k[0, :, t]
            err = v[0, :, t] - torch.einsum("gk,gkv->gv", pk, S)
            inn[:, t] = err.norm(dim=-1)
            S = gamma[0, :, t, :, None] * S + beta[0, :, t, None, None] * pk[..., None] * err[:, None, :]
        kn = torch.nn.functional.normalize(k_raw[0], dim=-1)
        sims = kn @ kn.transpose(-1, -2)
        t_idx = torch.arange(T)
        sims = sims.masked_fill(~(t_idx[None, :] < t_idx[:, None])[None], -1.0)
        nov = 1.0 - sims.max(dim=-1).values
        nov[:, 0] = 1.0
        trace = nov * inn

    def _prefix_topk(tr, seq_len, k):
        order = torch.argsort(tr, descending=True)
        rank_of = torch.empty(seq_len, dtype=torch.long)
        rank_of[order] = torch.arange(seq_len)
        out = torch.full((seq_len, k), -1, dtype=torch.int16)
        for t in range(seq_len):
            pr = rank_of[: t + 1]
            idx = torch.arange(t + 1) if (t + 1 <= k) else pr.topk(k, largest=False).indices
            out[t, : len(idx)] = idx.to(torch.int16)
        return out

    ref = torch.stack([_prefix_topk(trace[g], T, K) for g in range(n_kv)])

    for g in range(n_kv):
        for t in range(T):
            s_got = sorted(int(x) for x in got[g, t].tolist() if x >= 0)
            s_ref = sorted(int(x) for x in ref[g, t].tolist() if x >= 0)
            assert s_got == s_ref, f"Mismatch at g={g}, t={t}: {s_got} vs {s_ref}"


def test_gptq_act_order_and_embed_bits():
    set_seed(0)
    inf, out, n = 256, 64, 4096
    C = torch.randn(inf, inf) / inf ** 0.5
    X = torch.randn(n, inf) @ C
    W = torch.randn(out, inf) / inf ** 0.5
    H = 2.0 * X.T @ X

    lin_act = torch.nn.Linear(inf, out, bias=False)
    lin_act.weight.data = W.clone()
    deq_act, sb_act = gptq_quantize_linear(lin_act, H.clone(), group=GROUP, damping=DAMPING, act_order=True)
    deq_rtn, sb_rtn = int4_group_fakequant(W.clone(), group=GROUP)
    assert sb_act == sb_rtn
    err_act = float((((deq_act - W) @ X.T) ** 2).mean())
    err_rtn = float((((deq_rtn - W) @ X.T) ** 2).mean())
    assert err_act < err_rtn, f"act_order MSE {err_act} !< rtn {err_rtn}"

    # Verify embed_bits=8 keeps tied embed/lm_head at int8 precision (much lower err than int4)
    m8 = _tiny_qwen(seed=0)
    m4 = _tiny_qwen(seed=0)
    seqs = [torch.randint(0, 256, (32,)) for _ in range(3)]
    h8 = hessian_capture(m8, seqs, torch.device("cpu"))
    h4 = {k: v.clone() for k, v in h8.items()}
    orig_w = m8.lm_head.weight.data.clone()
    ob8, qb8 = quantize_model(m8, h8, act_order=True, embed_bits=8)
    ob4, qb4 = quantize_model(m4, h4, act_order=True, embed_bits=4)
    assert ob8 == ob4
    assert qb8 > qb4  # int8 lm_head uses slightly more bits than int4
    err_emb8 = (m8.model.embed_tokens.weight.data - orig_w).pow(2).mean().item()
    err_emb4 = (m4.model.embed_tokens.weight.data - orig_w).pow(2).mean().item()
    assert err_emb8 < err_emb4 * 0.05, f"int8 emb err {err_emb8} not << int4 {err_emb4}"


def test_tomography_compiler_budget_and_heterogeneous_prefill_equiv(tmp_path):
    import json
    from palimpsest.compiler.allocate import DEFAULT_BUDGET, compile_slot_allocation

    # Self-contained tomography fixture (mirrors 28-layer retrieval circuit: L14/L16/L19/L23 hot, L00/L13 local)
    heads = []
    layers_fit = {}
    for li in range(28):
        ret = 0.85 if li in (14, 16, 19, 23) else (0.02 if li in (0, 13) else 0.15)
        for hi in range(12):
            heads.append({"layer": li, "head": hi, "retrieval_mass_synth": ret, "nonlocal_mass_prose": 0.1})
        layers_fit[str(li)] = {"delta_localsink": [0.25 if li in (14, 16, 19, 23) else 0.08] * 12}
    hp = tmp_path / "head_profiles.json"
    fl = tmp_path / "fits_localsink.json"
    hp.write_text(json.dumps({"summary": {"n_layers": 28}, "heads": heads}))
    fl.write_text(json.dumps({"layers": layers_fit}))
    plan = compile_slot_allocation(head_profiles_path=hp, fits_localsink_path=fl, ret_weight=2.0)
    ks = plan["k_per_layer"]
    assert len(ks) == 28
    assert plan["total_slots"] == sum(ks) == DEFAULT_BUDGET
    assert max(ks) <= 384 and min(ks) >= 16
    # Retrieval circuit (L14/L16/L19/L23) must receive strictly more slots than local L00/L13
    assert ks[14] > ks[0] and ks[19] > ks[13]

    # Verify heterogeneous per-layer n_store ([0, 16, 64]) matches serial vs batched prefill
    model = _tiny_qwen(seed=7)
    model, _ = graft_model(model, fits_dir=None)
    for l in model.model.layers:
        l.self_attn.gate.fill_(1.0)
    het_k = [0, 16, 64]

    def setup():
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            attn.enable_stateful(store_enabled=True, n_store=het_k[i])
            g = torch.Generator().manual_seed(200 + i)
            rf = GatedDeltaFitter(attn.n_q, attn.n_kv, attn.d_h, attn.gate.device)
            with torch.no_grad():
                for p in rf.parameters():
                    p.add_(0.05 * torch.randn(p.shape, generator=g))
            attn.state.read_fitter = rf
            s = SharpParams(attn.n_q, attn.d_h, attn.gate.device)
            with torch.no_grad():
                s.b_sink.copy_(torch.randn(s.b_sink.shape, generator=g) * 0.5)
                s.b_store.copy_(torch.randn(s.b_store.shape, generator=g) * 0.5)
            attn.state.sharp = s

    ids = torch.randperm(256)[:150][None]
    with torch.no_grad():
        setup()
        _, logits_s = sequential_prefill(model, ids)
        bytes_het = sum(l.self_attn.state.state_bytes() for l in model.model.layers)
        setup()
        _, logits_b = batch_prefill_x0(model, ids)
    dev = (logits_s - logits_b).abs().max().item()
    assert dev < 1e-4, f"heterogeneous serial vs batch dev {dev}"
    assert bytes_het > 0

