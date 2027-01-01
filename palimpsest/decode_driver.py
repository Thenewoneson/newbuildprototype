"""Token-by-token driver for stateful (converted) models.

Handles: state prefill (batch-capture replay for mixed configs; sequential
or single-forward batched replay for all-bounded X0 configs), greedy
generation, and per-step logit traces against a pristine teacher consuming
the same tokens.
"""

import torch

from palimpsest.capture import AttentionTap, capture_sequence
from palimpsest.operators.decode import LayerState


def enable_states(model, fits_dir, read_tag=None, store_enabled=False,
                  sharp_tag=None, k_per_layer=None):
    """Attach fresh LayerStates to every grafted layer."""
    from palimpsest.operators.fitting import GatedDeltaFitter
    from palimpsest.operators.train_composite import SharpParams
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        n_st = 128 if k_per_layer is None else int(k_per_layer[i])
        attn.enable_stateful(store_enabled=store_enabled, n_store=n_st)
        if read_tag is not None:
            rf = GatedDeltaFitter(attn.n_q, attn.n_kv, attn.d_h, attn.gate.device)
            rf.load_state_dict(
                torch.load(fits_dir / f"L{i:02d}_{read_tag}.pt", weights_only=True,
                           map_location="cpu"))
            attn.state.read_fitter = rf
        if sharp_tag is not None:
            sp = SharpParams(attn.n_q, attn.d_h, attn.gate.device)
            sp.load_state_dict(
                torch.load(fits_dir / f"L{i:02d}_{sharp_tag}.pt", weights_only=True,
                           map_location="cpu"))
            attn.state.sharp = sp


@torch.no_grad()
def prefill_mixed(model, tap, ids):
    """Mixed config: one batch forward fills teacher KV caches (stateless
    graft path handles converted heads); captured q/k/v replays into states."""
    for layer in model.model.layers:
        layer.self_attn.disable_stateful()
    # capture needs eager attentions? no — only hooked projections
    tap.clear()
    out = model(ids, use_cache=True)
    cache = out.past_key_values
    from palimpsest.capture import apply_rope, rope_cos_sin
    T = ids.shape[1]
    theta = model.config.rope_parameters["rope_theta"]
    d_h = model.config.hidden_size // model.config.num_attention_heads
    cos, sin = rope_cos_sin(T, d_h, theta, ids.device)
    logits = out.logits
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        q_raw = tap.heads(i, "q_proj", attn.n_q)
        k_raw = tap.heads(i, "k_proj", attn.n_kv)
        v = tap.heads(i, "v_proj", attn.n_kv)
        q_rot = apply_rope(q_raw, cos, sin)
        k_rot = apply_rope(k_raw, cos, sin)
        st = attn._pending_state
        for t in range(T):
            st.step(q_raw[:, t], k_raw[:, t], q_rot[:, t], k_rot[:, t], v[:, t])
        attn.state = st
    tap.clear()
    return cache, logits


@torch.no_grad()
def setup_mixed(model, fits_dir, ids, gates_per_layer):
    """Set gates, prefill states + teacher cache for a mixed config."""
    tap = AttentionTap(model)
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        attn.gate.copy_(gates_per_layer[i])
        attn.enable_stateful(store_enabled=False)
        attn._pending_state = attn.state
        attn.state = None  # stateless during prefill
    cache, logits = prefill_mixed(model, tap, ids)
    tap.remove()
    return cache, logits


@torch.no_grad()
def sequential_prefill(model, ids):
    """All-bounded (X0) config: feed the prompt one token at a time — the
    model's own hidden states drive every layer's state. No KV cache exists;
    positions are driven explicitly. Returns (position_counter, logits)."""
    logits = None
    device = ids.device
    for t in range(ids.shape[1]):
        pos = torch.tensor([t], device=device)
        out = model(ids[:, t : t + 1], use_cache=False,
                    cache_position=pos, position_ids=pos[None])
        logits = out.logits
    return ids.shape[1], logits


@torch.no_grad()
def batch_prefill_x0(model, ids):
    """All-bounded (X0) prefill in ONE batched forward: each grafted layer
    replays its LayerState over the whole prompt (store-aware composite —
    admission/eviction sequential and exact, ring/sinks batched slicing)
    instead of running a full model forward per prompt token. Same contract
    as sequential_prefill: returns (position_counter, last-token logits) and
    leaves every layer's final LayerState in place for X0 decode. Requires
    fresh states (enable_states) and all gates == 1.

    Matches sequential_prefill to fp-reorder precision (~1e-6) whenever the
    store's discrete admission decisions are well-conditioned. Caveat: with
    heavily duplicated tokens, layer-0 keys are near-identical, novelty ~= 0
    makes admission/eviction scores fp-scale ties, and the two evaluation
    orders can legitimately keep different (equally-scored) store slots —
    a property of the discrete admission rule, not of batching."""
    if ids.shape[1] == 1:
        return sequential_prefill(model, ids)
    flagged = []
    for layer in model.model.layers:
        attn = layer.self_attn
        assert getattr(attn, "state", None) is not None, (
            "batch_prefill_x0 needs every layer grafted with states enabled "
            "(call enable_states first)")
        assert bool((attn.gate == 1).all()), (
            "batch_prefill_x0 is the pure-X0 path (all gates == 1)")
        assert attn.state.t == 0, (
            "batch_prefill_x0 needs fresh states (call enable_states first)")
        attn._batch_replay = True
        flagged.append(attn)
    try:
        out = model(ids, use_cache=False)
    finally:
        for attn in flagged:
            attn._batch_replay = False
    return ids.shape[1], out.logits[:, -1:]


@torch.no_grad()
def generate_traced(model, teacher, ids, n_new, cache, last_logits,
                    teacher_forced_ids=None):
    """Greedy-generate n_new tokens (or consume teacher_forced_ids), tracing
    per-step KL(teacher || student) with a pristine teacher on the same
    prefix. Returns dict with tokens, kls, teacher_nll of emitted tokens."""
    t_out = teacher(ids, use_cache=True)
    t_cache = t_out.past_key_values
    t_logits = t_out.logits

    toks, kls, t_nll, s_nll = [], [], [], []
    cur_s, cur_t = last_logits[:, -1], t_out.logits[:, -1]
    for step in range(n_new):
        ls = torch.log_softmax(cur_s.float(), dim=-1)
        lt = torch.log_softmax(cur_t.float(), dim=-1)
        kls.append(float((lt.exp() * (lt - ls)).sum()))
        if teacher_forced_ids is not None:
            nxt = teacher_forced_ids[:, step : step + 1]
        else:
            nxt = cur_s.argmax(-1, keepdim=True)
        t_nll.append(float(-lt[0, nxt[0, 0]]))
        s_nll.append(float(-ls[0, nxt[0, 0]]))
        toks.append(int(nxt))
        if isinstance(cache, int):  # X0 mode: explicit positions, no cache
            pos = torch.tensor([cache], device=nxt.device)
            s_out = model(nxt, use_cache=False, cache_position=pos,
                          position_ids=pos[None])
            cache = cache + 1
        else:
            s_out = model(nxt, past_key_values=cache, use_cache=True)
            cache = s_out.past_key_values
        cur_s = s_out.logits[:, -1]
        t_step = teacher(nxt, past_key_values=t_cache, use_cache=True)
        t_cache = t_step.past_key_values
        cur_t = t_step.logits[:, -1]
    return {"tokens": toks, "kl": kls, "teacher_nll": t_nll, "student_nll": s_nll}
