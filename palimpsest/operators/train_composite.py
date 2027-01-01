"""Differentiable batch composite for recovery training (Phase 3a).

Subset read via gather over exactly the allowed positions per row
(window ∪ sinks ∪ store columns, decode-dedupe semantics), with trainable
per-head sharpening eta and query-conditioned mass gate mu. Delta scan via
the existing GatedDeltaFitter (chunked, state detached between chunks).
"""

import math

import torch
import torch.nn.functional as F

WINDOW, SINK = 64, 4


def build_gather(store_idx, T, device, drop_mask=None):
    """store_idx: (T, K) int16 store contents at each step (-1 pad).
    drop_mask: optional (T, K) bool — True marks store slots dropped for
    compression-aware training (Stage-G); excluded from the valid set.
    Returns idx (T, W+SINK+K) long and valid (T, W+SINK+K) bool with
    decode dedupe: sinks only when left of the window; store slots only
    when >= SINK and left of the window."""
    K = store_idx.shape[1]
    t_idx = torch.arange(T, device=device)
    win = t_idx[:, None] - torch.arange(WINDOW - 1, -1, -1, device=device)[None]  # (T, W)
    win_valid = win >= 0
    ring_start = (t_idx - WINDOW + 1).clamp(min=0)  # first in-window position
    sink = torch.arange(SINK, device=device)[None].expand(T, SINK)
    sink_valid = sink < ring_start[:, None]
    st = store_idx.to(device).long()
    st_valid = (st >= SINK) & (st < ring_start[:, None])
    if drop_mask is not None:
        st_valid = st_valid & ~drop_mask.to(device)
    idx = torch.cat([win.clamp(min=0), sink, st.clamp(min=0)], dim=1)
    valid = torch.cat([win_valid, sink_valid, st_valid], dim=1)
    return idx, valid


def subset_read(q_rot, k_rot, v_full, idx, valid, eta=None, w_mass=None,
                b_mass=None, q_raw=None, b_sink=None, b_store=None):
    """q_rot: (H,T,d); k_rot/v_full: (H,T,d); idx/valid: (T,P).
    Returns (H,T,d). eta: (H,), w_mass: (H,d), b_mass: (H,), b_sink: (H,),
    b_store: (H,) — all None disables sharpening, tier biases, and mass gate
    (plain renormalized subset softmax, matching decode with sharp=None)."""
    H, T, d = q_rot.shape
    Kg = k_rot[:, idx]      # (H, T, P, d)
    Vg = v_full[:, idx]
    scores = torch.einsum("htd,htpd->htp", q_rot, Kg) / math.sqrt(d)
    if eta is not None:
        scores = eta[:, None, None] * scores
    if b_sink is not None or b_store is not None:
        scores = scores.clone()
        if b_sink is not None:
            scores[:, :, WINDOW : WINDOW + SINK] = (
                scores[:, :, WINDOW : WINDOW + SINK] + b_sink[:, None, None]
            )
        if b_store is not None and scores.shape[2] > WINDOW + SINK:
            scores[:, :, WINDOW + SINK :] = (
                scores[:, :, WINDOW + SINK :] + b_store[:, None, None]
            )
    scores = scores.masked_fill(~valid[None], float("-inf"))
    A = torch.softmax(scores.float(), dim=-1)
    o = torch.einsum("htp,htpd->htd", A, Vg.float())
    if w_mass is not None:
        mu = torch.sigmoid(
            torch.einsum("htd,hd->ht", q_raw, w_mass) / math.sqrt(d) + b_mass[:, None])
        o = o * mu[..., None]
    return o


class SharpParams(torch.nn.Module):
    def __init__(self, n_q, d_h, device):
        super().__init__()
        self.eta = torch.nn.Parameter(torch.ones(n_q, device=device))
        self.w_mass = torch.nn.Parameter(torch.zeros(n_q, d_h, device=device))
        self.b_mass = torch.nn.Parameter(torch.full((n_q,), 4.0, device=device))
        # Per-head tier logit offsets (Stage-H): zero-initialized so legacy
        # checkpoints start bit-identical and each head can independently
        # attenuate or boost sink / episodic-store attention mass.
        self.b_sink = torch.nn.Parameter(torch.zeros(n_q, device=device))
        self.b_store = torch.nn.Parameter(torch.zeros(n_q, device=device))
        # sigmoid(4) ~= 0.982: start near mass 1 so step-0 matches the
        # zero-shot composite the delta_store fitters were fit against.
        self._register_load_state_dict_pre_hook(self._upgrade_legacy_state_dict)

    @staticmethod
    def _upgrade_legacy_state_dict(state_dict, prefix, *args):
        """Backward-compatible loader for pre-Stage-H 3-key SharpParams."""
        eta_key = prefix + "eta"
        if eta_key in state_dict:
            eta = state_dict[eta_key]
            for name in ("b_sink", "b_store"):
                k = prefix + name
                if k not in state_dict:
                    state_dict[k] = torch.zeros_like(eta)


@torch.no_grad()
def online_store_idx(fitter_adm, k_raw, v, K: int = 128):
    """On-policy causal store indices (B, G, T, K) int16 matching
    19_build_training_set.py's admission_trace + prefix_topk_indices.
    k_raw, v: (B, G, T, d) fp32."""
    B, G, T, d = k_raw.shape
    BG = B * G
    S_bg = torch.zeros(BG, d, d, device=k_raw.device, dtype=torch.float32)
    phi_k = F.normalize(
        torch.einsum("bgtd,gde->bgte", k_raw.float(), fitter_adm.w_k.float()), dim=-1
    ).reshape(BG, T, d)
    gamma, beta = fitter_adm.gates(k_raw.float())
    gt_bg = gamma.reshape(BG, T, d)
    bt_bg = beta.reshape(BG, T)
    vt_bg = v.float().reshape(BG, T, d)
    inn = torch.empty(BG, T, device=k_raw.device, dtype=torch.float32)
    for t in range(T):
        pk = phi_k[:, t]
        pred = torch.bmm(pk.unsqueeze(1), S_bg).squeeze(1)
        err = vt_bg[:, t] - pred
        inn[:, t] = err.norm(dim=-1)
        S_bg = (
            gt_bg[:, t].unsqueeze(2) * S_bg
            + (bt_bg[:, t].unsqueeze(1) * pk).unsqueeze(2) * err.unsqueeze(1)
        )
    inn = inn.reshape(B, G, T)
    kn = F.normalize(k_raw.float(), dim=-1)
    sims = torch.einsum("bgtd,bgsd->bgts", kn, kn)
    t_idx = torch.arange(T, device=k_raw.device)
    sims = sims.masked_fill(~(t_idx[None, :] < t_idx[:, None])[None, None], -1.0)
    nov = 1.0 - sims.max(dim=-1).values
    nov[:, :, 0] = 1.0
    score = nov * inn  # (B, G, T)
    causal_scores = score[:, :, None, :].expand(B, G, T, T).masked_fill(
        t_idx[None, :] > t_idx[:, None], float("-inf")
    )
    k_eff = min(K, T)
    top_vals, top_idx = causal_scores.topk(k_eff, dim=-1)
    top_idx = top_idx.masked_fill(torch.isinf(top_vals), -1)
    if k_eff < K:
        pad = torch.full((B, G, T, K - k_eff), -1, dtype=top_idx.dtype, device=top_idx.device)
        top_idx = torch.cat([top_idx, pad], dim=-1)
    return top_idx.to(torch.int16)


def block_forward(layer, h_in, cos, sin, store_idx_groups, fitter, sharp,
                  chunk=128, slot_drop_groups=None, adm_fitter=None, store_k=128):
    """Differentiable Qwen2 block with the composite mixer.
    h_in: (B, T, hidden) fp32. store_idx_groups: list over batch of
    (G, T, K) int16, OR None when adm_fitter is provided (on-policy Stage-H).
    slot_drop_groups: optional list over batch of (G, T, K) bool — True drops
    that store slot (Stage-G compression-aware training).
    Returns h_out_pred (B, T, hidden)."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    attn = layer.self_attn
    B, T, hidden = h_in.shape
    n_q, n_kv = attn.config.num_attention_heads, attn.config.num_key_value_heads
    d_h = hidden // n_q
    n_rep = n_q // n_kv

    x = layer.input_layernorm(h_in)
    shape = (B, T, -1, d_h)
    q_raw = attn.q_proj(x).view(shape).transpose(1, 2)
    k_raw = attn.k_proj(x).view(shape).transpose(1, 2)
    v = attn.v_proj(x).view(shape).transpose(1, 2)
    q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos[None], sin[None])

    if store_idx_groups is None:
        assert adm_fitter is not None, "Need store_idx_groups or adm_fitter"
        s_all = online_store_idx(adm_fitter, k_raw.detach(), v.detach(), K=store_k)
        store_idx_groups = [s_all[b] for b in range(B)]

    b_sink = getattr(sharp, "b_sink", None)
    b_store = getattr(sharp, "b_store", None)
    outs = []
    for b in range(B):
        g_idx, g_valid = [], []
        for g in range(n_kv):
            drop = None if slot_drop_groups is None else slot_drop_groups[b][g]
            idx, valid = build_gather(store_idx_groups[b][g], T, h_in.device,
                                      drop_mask=drop)
            g_idx.append(idx)
            g_valid.append(valid)
        per_head = []
        for g in range(n_kv):
            hs = slice(g * n_rep, (g + 1) * n_rep)
            k_full = k_rot[b, g][None].expand(n_rep, T, d_h)
            v_full = v[b, g][None].expand(n_rep, T, d_h)
            per_head.append(subset_read(
                q_rot[b, hs], k_full, v_full, g_idx[g], g_valid[g],
                sharp.eta[hs], sharp.w_mass[hs], sharp.b_mass[hs], q_raw[b, hs],
                None if b_sink is None else b_sink[hs],
                None if b_store is None else b_store[hs]))
        outs.append(torch.cat(per_head, dim=0))
    subset_out = torch.stack(outs)  # (B, n_q, T, d)

    # delta on the residual, chunked with state detach
    S = fitter.init_state(B, h_in.device)
    d_outs = []
    for c in range(math.ceil(T / chunk)):
        sl = slice(c * chunk, min((c + 1) * chunk, T))
        phi_k, phi_q = fitter.features(k_raw[:, :, sl], q_raw[:, :, sl])
        gamma, beta = fitter.gates(k_raw[:, :, sl])
        mask = torch.ones(B, sl.stop - sl.start, device=h_in.device)
        out, S = fitter.scan(S, phi_k, phi_q, v[:, :, sl], gamma, beta, mask)
        S = S.detach()
        d_outs.append(out)
    delta_out = torch.cat(d_outs, dim=2)

    o_heads = subset_out + delta_out  # (B, n_q, T, d)
    merged = o_heads.transpose(1, 2).reshape(B, T, hidden)
    h_mid = h_in + attn.o_proj(merged)
    return h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
