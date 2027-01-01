"""Fit upgraded L3 GatedDelta operators (beta in (0,2) + w_v + [8..16384] half-lives)
directly against the exact X2 residual `o_teacher - o_X2_subset` on disjoint T=2048/4096
wikitext-train sequences using the fused Metal backward kernel `gated_delta_scan_diff`.

Works identically for both Qwen2.5-1.5B and Qwen2.5-7B in ~1.5-3 minutes on Apple Silicon.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/34_fit_delta_mlx.py \
      --model Qwen/Qwen2.5-1.5B \
      --head-profiles reports/head_profiles.json \
      --fits-localsink reports/fits_localsink.json \
      --adm-gates runs/phase5_1p5b/adm_gates_v2.npz \
      --total-group-slots 34000 --frac-ep 0.85 --l2-bits 8 \
      --out runs/phase5_1p5b/delta_x2.npz
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from datasets import load_dataset
from mlx_lm import load

from palimpsest.compiler.allocate import compile_kv_group_allocation
from palimpsest.mlx_x0.admission_gate import load_admission_gates
from palimpsest.mlx_x0.engine import (
    X0Config,
    X0LayerState,
    _delta_gates,
    _l2_norm,
    extract_rope_inv_freq,
    make_default_layer_params,
)
from palimpsest.mlx_x0.kernels import gated_delta_scan_diff


def load_disjoint_prose_train(tokenizer, n_seq: int, seq_len: int, seed: int = 303) -> np.ndarray:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    articles, buf = [], []
    for row in ds:
        line = row["text"]
        if line.startswith(" = ") and not line.startswith(" = = ") and buf:
            txt = "".join(buf)
            if len(txt) > 2500:
                articles.append(txt)
            buf = [line]
        else:
            buf.append(line)
    if buf and len("".join(buf)) > 2500:
        articles.append("".join(buf))
    rng = random.Random(seed)
    rng.shuffle(articles)
    seqs, idx = [], 0
    for _ in range(n_seq):
        toks = []
        while len(toks) < seq_len and idx < len(articles):
            toks.extend(tokenizer.encode(articles[idx], add_special_tokens=False))
            idx += 1
        if len(toks) >= seq_len:
            seqs.append(toks[:seq_len])
    return np.asarray(seqs, dtype=np.int32)


def fit_one_layer_delta(
    q_all: np.ndarray,    # (N, H, T, d) float32
    k_all: np.ndarray,    # (N, G, T, d) float32
    v_all: np.ndarray,    # (N, G, T, d) float32
    tgt_all: np.ndarray,  # (N, H, T, d) float32  (o_teacher - o_X2_subset)
    o_ref_var: np.ndarray,# (H,) float32 teacher head output variance
    chunk: int = 256,
    steps: int = 60,
    lr: float = 3e-3,
    beta_scale: float = 1.0,
    max_half_life: float = 1024.0,
    min_half_life: float = 32.0,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict]:
    N, G, T, d = k_all.shape
    H = q_all.shape[1]
    n_rep = H // G

    eye_g = np.broadcast_to(np.eye(d, dtype=np.float32)[None], (G, d, d)).copy()
    eye_h = np.broadcast_to(np.eye(d, dtype=np.float32)[None], (H, d, d)).copy()
    half_lives = np.geomspace(min_half_life, max_half_life, d).astype(np.float32)
    b_g = np.log(np.expm1(np.log(2.0) / half_lives)).astype(np.float32)
    b_g_floor = float(np.log(np.expm1(np.log(2.0) / max_half_life)))

    params = {
        "w_k": mx.array(eye_g),
        "w_q": mx.array(eye_h),
        "w_v": mx.array(eye_g),
        "b_gamma": mx.broadcast_to(mx.array(b_g)[None, :], (G, d)),
        "w_gamma": mx.zeros((G, d), dtype=mx.float32),
        "b_beta": mx.full((G,), -1.0, dtype=mx.float32),
        "w_beta": mx.zeros((G, d), dtype=mx.float32),
        "gain": mx.full((H, d), 0.1, dtype=mx.float32),
    }

    Q_mx = mx.array(q_all)
    K_mx = mx.array(k_all)
    V_mx = mx.array(v_all)
    Y_mx = mx.array(tgt_all)
    var_mx = mx.array(np.maximum(o_ref_var, 1e-4))  # (H,)

    # Ignore first W=64 tokens where subset == exact teacher (target == 0)
    def loss_fn(p, qb, kb, vb, yb):
        # qb: (B, H, T, d), kb/vb: (B, G, T, d), yb: (B, H, T, d)
        B = kb.shape[0]
        S = mx.zeros((B * G, d, d), dtype=mx.float32)
        total_sq = mx.zeros((H,), dtype=mx.float32)
        cnt = 0
        for c0 in range(0, T, chunk):
            c1 = min(c0 + chunk, T)
            kc = kb[:, :, c0:c1, :]  # (B, G, c, d)
            qc = qb[:, :, c0:c1, :]  # (B, H, c, d)
            vc = vb[:, :, c0:c1, :]  # (B, G, c, d)
            pk = _l2_norm(mx.einsum("bgtd,gde->bgte", kc, p["w_k"])).reshape(B * G, c1 - c0, d)
            pq = _l2_norm(mx.einsum("bhtd,hde->bhte", qc, p["w_q"])).reshape(B * G, n_rep, c1 - c0, d)
            vr = mx.einsum("bgtd,gde->bgte", vc, p["w_v"]).reshape(B * G, c1 - c0, d)
            shift = mx.einsum("bgtd,gd->bgt", kc, p["w_gamma"])
            ga = mx.exp(-mx.logaddexp(p["b_gamma"][None, :, None, :] + shift[:, :, :, None], 0.0)).reshape(B * G, c1 - c0, d)
            be = (beta_scale * mx.sigmoid(p["b_beta"][None, :, None] + mx.einsum("bgtd,gd->bgt", kc, p["w_beta"]))).reshape(B * G, c1 - c0)
            out, S = gated_delta_scan_diff(S, pk, pq, vr, ga, be)
            S = mx.stop_gradient(S)
            out_h = out.reshape(B, H, c1 - c0, d) * p["gain"][None, :, None, :]
            if c1 > 64:
                s0 = max(0, 64 - c0)
                diff = out_h[:, :, s0:, :] - yb[:, :, c0 + s0 : c1, :]
                total_sq = total_sq + mx.sum(diff * diff, axis=(0, 2, 3))
                cnt += B * (c1 - (c0 + s0)) * d
        rel_mse = total_sq / (float(max(1, cnt)) * var_mx)
        return mx.mean(rel_mse)

    vg = mx.value_and_grad(loss_fn)
    opt = optim.AdamW(learning_rate=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    bs = min(4, N)

    # Measure initial zero-delta relative error
    init_rel = float(np.mean(np.sum(tgt_all[:, :, 64:, :] ** 2, axis=(0, 2, 3)) / (N * (T - 64) * d * np.maximum(o_ref_var, 1e-4))))
    loss_val = init_rel
    for step in range(steps):
        idx = mx.array(rng.integers(0, N, size=(bs,)), dtype=mx.int32)
        loss, grads = vg(params, Q_mx[idx], K_mx[idx], V_mx[idx], Y_mx[idx])
        # Clip global grad norm
        gnorm = mx.sqrt(sum(mx.sum(g * g) for g in grads.values()) + 1e-12)
        scale = mx.minimum(1.0, 1.0 / gnorm)
        grads = {k: g * scale for k, g in grads.items()}
        params = opt.apply_gradients(grads, params)
        # Enforce ergodic contraction ceiling on b_gamma (half-life <= max_half_life so S is stationary at 64K-128K!)
        params["b_gamma"] = mx.maximum(params["b_gamma"], b_g_floor)
        if step % 10 == 0 or step == steps - 1:
            mx.eval(loss, params)
            loss_val = float(loss.item())

    out_np = {k: np.array(v, dtype=np.float32) for k, v in params.items()}
    out_np["beta_scale"] = np.array([beta_scale], dtype=np.float32)
    return out_np, {"init_rel": round(init_rel, 4), "final_rel": round(loss_val, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--head-profiles", required=True)
    ap.add_argument("--fits-localsink", default="")
    ap.add_argument("--adm-gates", required=True)
    ap.add_argument("--total-group-slots", type=int, default=34000)
    ap.add_argument("--ret-weight", type=float, default=8.0)
    ap.add_argument("--min-k", type=int, default=32)
    ap.add_argument("--max-k", type=int, default=7168)
    ap.add_argument("--power", type=float, default=1.0)
    ap.add_argument("--frac-ep", type=float, default=0.85)
    ap.add_argument("--l2-bits", type=int, default=8)
    ap.add_argument("--sink", type=int, default=16)
    ap.add_argument("--w-med", type=int, default=0)
    ap.add_argument("--beta-scale", type=float, default=1.0)
    ap.add_argument("--max-half-life", type=float, default=1024.0)
    ap.add_argument("--span-pool-k", type=int, default=1)
    ap.add_argument("--span-pool-alpha", type=float, default=0.5)
    ap.add_argument("--n-seq", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--sub-chunk", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--steps", type=int, default=55)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    model, tok = load(args.model)
    m = model.model
    n_layers = len(m.layers)
    n_q = m.layers[0].self_attn.n_heads
    n_kv = m.layers[0].self_attn.n_kv_heads
    d_h = int(getattr(m.layers[0].self_attn, "head_dim", model.args.hidden_size // n_q))
    inv_freq = extract_rope_inv_freq(m.layers[0].self_attn.rope, d_h)
    n_rep = n_q // n_kv

    plan = compile_kv_group_allocation(
        head_profiles_path=Path(args.head_profiles),
        fits_localsink_path=Path(args.fits_localsink) if args.fits_localsink else None,
        n_kv=n_kv, total_group_slots=args.total_group_slots,
        ret_weight=args.ret_weight, min_k=args.min_k, max_k=args.max_k, power=args.power,
    )
    k_grid = plan["k_per_group"]
    k_ep = [[int(round(k * args.frac_ep)) for k in row] for row in k_grid]
    k_hh = [[k - e for k, e in zip(row, erow)] for row, erow in zip(k_grid, k_ep)]

    gates = load_admission_gates(Path(args.adm_gates), n_layers)
    dummy_params = make_default_layer_params(n_layers, n_q, n_kv, d_h)
    for li in range(n_layers):
        dummy_params[li].adm_gate = gates[li]

    cfg = X0Config(
        [64] * n_layers, k_ep, k_hh, sink=args.sink, w_med=args.w_med, nov_mode="none", ep_score_mode="gate",
        span_pool_k=args.span_pool_k, span_pool_alpha=args.span_pool_alpha,
        use_delta=False, use_sharp=False, state_dtype=mx.bfloat16, l2_bits=args.l2_bits,
    )

    seqs_np = load_disjoint_prose_train(tok, args.n_seq, args.seq_len)
    N, T = seqs_np.shape
    print(f"Loaded {args.model} ({n_layers}L, Hq={n_q}, Hkv={n_kv}, d={d_h}) + {N} disjoint T={T} train docs in {time.time()-t0:.1f}s", flush=True)

    h_all = [m.embed_tokens(mx.array(seqs_np[b : b + 1])).astype(mx.bfloat16) for b in range(N)]
    mx.eval(*h_all)

    saved = {}
    for li, layer in enumerate(m.layers):
        tl = time.time()
        attn = layer.self_attn
        q_l, k_l, v_l, tgt_l, o_sq_l = [], [], [], [], []
        new_h = []
        for b in range(N):
            hb = h_all[b].astype(mx.float32)
            x = mx.fast.rms_norm(hb, layer.input_layernorm.weight.astype(mx.float32), layer.input_layernorm.eps).astype(mx.bfloat16)
            q_raw = attn.q_proj(x).astype(mx.float32).reshape(1, T, n_q, d_h).transpose(0, 2, 1, 3)
            k_raw = attn.k_proj(x).astype(mx.float32).reshape(1, T, n_kv, d_h).transpose(0, 2, 1, 3)
            v = attn.v_proj(x).astype(mx.float32).reshape(1, T, n_kv, d_h).transpose(0, 2, 1, 3)
            q_rot = attn.rope(q_raw)
            k_rot = attn.rope(k_raw)

            # Exact teacher attention output
            o_t = mx.fast.scaled_dot_product_attention(q_rot, k_rot, v, scale=attn.scale, mask="causal")[0]  # (H, T, d)

            # Exact X2 subset output (strictly causal, small chunk to match decode W=64!)
            st = X0LayerState(dummy_params[li], n_q, n_kv, d_h, 64, k_ep[li], k_hh[li], cfg, inv_freq=inv_freq)
            sub_chunks = []
            sc_sz = args.sub_chunk
            for c0 in range(0, T, sc_sz):
                c1 = min(c0 + sc_sz, T)
                sc = st.forward_chunk(q_raw[0, :, c0:c1], k_raw[0, :, c0:c1], q_rot[0, :, c0:c1], k_rot[0, :, c0:c1], v[0, :, c0:c1])
                sub_chunks.append(sc)
                mx.eval(sc, *st.eval_tensors())
            o_sub = mx.concatenate(sub_chunks, axis=1)  # (H, T, d)
            res = o_t - o_sub

            # Advance hidden state with teacher output
            o_flat = o_t.transpose(1, 0, 2).reshape(1, T, -1).astype(mx.bfloat16)
            hb = hb + attn.o_proj(o_flat).astype(mx.float32)
            xn = mx.fast.rms_norm(hb, layer.post_attention_layernorm.weight.astype(mx.float32), layer.post_attention_layernorm.eps).astype(mx.bfloat16)
            mid = (nn.silu(layer.mlp.gate_proj(xn).astype(mx.float32)) * layer.mlp.up_proj(xn).astype(mx.float32)).astype(mx.bfloat16)
            hb = hb + layer.mlp.down_proj(mid).astype(mx.float32)
            new_h.append(hb.astype(mx.bfloat16))

            o_sq = mx.mean(o_t[:, 64:, :] * o_t[:, 64:, :], axis=(1, 2))
            mx.eval(q_raw, k_raw, v, res, o_sq, new_h[-1])
            q_l.append(np.array(q_raw[0], dtype=np.float32))
            k_l.append(np.array(k_raw[0], dtype=np.float32))
            v_l.append(np.array(v[0], dtype=np.float32))
            tgt_l.append(np.array(res, dtype=np.float32))
            o_sq_l.append(np.array(o_sq, dtype=np.float32))

        h_all = new_h
        o_var = np.mean(np.stack(o_sq_l, 0), axis=0)
        fit_np, info = fit_one_layer_delta(
            np.stack(q_l, 0), np.stack(k_l, 0), np.stack(v_l, 0), np.stack(tgt_l, 0),
            o_var, chunk=args.chunk, steps=args.steps, lr=args.lr,
            beta_scale=args.beta_scale, max_half_life=args.max_half_life, seed=li,
        )
        for k_name, arr in fit_np.items():
            saved[f"L{li:02d}.{k_name}"] = arr
        saved[f"L{li:02d}.init_rel"] = np.array([info["init_rel"]], dtype=np.float32)
        saved[f"L{li:02d}.final_rel"] = np.array([info["final_rel"]], dtype=np.float32)
        print(f"L{li:02d}: rel_err {info['init_rel']:.4f} -> {info['final_rel']:.4f} ({time.time()-tl:.1f}s)", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **saved)
    print(f"Saved {n_layers} upgraded L3 GatedDelta fitters to {out_path} in {time.time()-t0:.1f}s total", flush=True)


if __name__ == "__main__":
    main()
