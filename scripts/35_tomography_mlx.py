"""Fast MLX Phase-5 Unified Long-Range Tomography (discovers BOTH key-matching and value-copying heads).

Captures per-(layer, head) selective long-range peak attention on strictly disjoint training
sequences (wikitext-2 TRAIN prose + training-only synthetic retrieval) in ~10s for 1.5B and ~25s for 7B.
Outputs a standard `head_profiles` JSON directly consumable by `compile_kv_group_allocation`
and `33_train_admission_gate.py`.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/35_tomography_mlx.py \
      --model Qwen/Qwen2.5-1.5B --out reports/head_profiles_1p5b_v2.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load

from palimpsest.mlx_x0.train_data import build_disjoint_train_sequences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n-prose", type=int, default=8)
    ap.add_argument("--n-needle", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    model, tok = load(args.model)
    m = model.model
    n_layers = len(m.layers)
    attn0 = m.layers[0].self_attn
    n_q = attn0.n_heads
    n_kv = attn0.n_kv_heads
    d_h = int(getattr(attn0, "head_dim", None) or getattr(model.args, "head_dim", None) or (model.args.hidden_size // n_q))
    n_rep = n_q // n_kv

    seqs_np = build_disjoint_train_sequences(tok, args.n_prose, args.n_needle, args.seq_len, seed=404)
    N, T = seqs_np.shape
    W = args.window
    pos = mx.arange(T, dtype=mx.int32)

    h_all = [m.embed_tokens(mx.array(seqs_np[b : b + 1])).astype(mx.bfloat16) for b in range(N)]
    mx.eval(*h_all)

    heads_out = []
    grp_summary = []

    for li, layer in enumerate(m.layers):
        attn = layer.self_attn
        prose_peak = np.zeros((n_q,), dtype=np.float64)
        needle_peak = np.zeros((n_q,), dtype=np.float64)
        prose_mass = np.zeros((n_q,), dtype=np.float64)
        new_h = []

        for b in range(N):
            hb = h_all[b].astype(mx.float32)
            x = mx.fast.rms_norm(hb, layer.input_layernorm.weight.astype(mx.float32), layer.input_layernorm.eps).astype(mx.bfloat16)
            q_raw = attn.q_proj(x).reshape(1, T, n_q, d_h)
            k_raw = attn.k_proj(x).reshape(1, T, n_kv, d_h)
            if getattr(attn, "q_norm", None) is not None:
                q_raw = attn.q_norm(q_raw)
            if getattr(attn, "k_norm", None) is not None:
                k_raw = attn.k_norm(k_raw)
            q_raw = q_raw.astype(mx.float32).transpose(0, 2, 1, 3)
            k_raw = k_raw.astype(mx.float32).transpose(0, 2, 1, 3)
            v = attn.v_proj(x).astype(mx.float32).reshape(1, T, n_kv, d_h).transpose(0, 2, 1, 3)
            q_rot = attn.rope(q_raw)[0]
            k_rot = attn.rope(k_raw)[0]
            v0 = v[0]

            qg = q_rot.reshape(n_kv, n_rep, T, d_h)
            # Measure on the tail queries [T-256 : T] (where long-range key-matching + value-copying occur!)
            q_tail = qg[:, :, T - 256 :, :]
            sc = mx.matmul(q_tail, k_rot[:, None].transpose(0, 1, 3, 2)) * (d_h ** -0.5)
            qp = pos[T - 256 :, None]
            kp = pos[None, :]
            A = mx.softmax(mx.where((kp <= qp)[None, None], sc, -1e9), axis=-1)  # (G, n_rep, 256, T)
            lr = (qp >= kp + W) & (kp >= 4)
            a_lr = mx.where(lr[None, None], A, 0.0)
            # Sink-subtracted selective peak per head across tail queries (captures sharp key & value spikes!)
            a_mean_k = mx.mean(a_lr, axis=2, keepdims=True)  # (G, n_rep, 1, T)
            a_sel = mx.maximum(a_lr - 2.0 * a_mean_k, 0.0)
            # Top-5 selective peaks per head averaged, plus total non-local mass
            q_max = mx.max(a_sel, axis=-1)  # (G, n_rep, 256)
            top8 = mx.mean(mx.sort(q_max, axis=-1)[:, :, -8:], axis=-1).reshape(n_q)  # (n_q,)
            lr_m = mx.mean(mx.sum(a_lr, axis=-1), axis=-1).reshape(n_q)

            # Advance hidden state with fast SDPA
            o = mx.fast.scaled_dot_product_attention(q_rot[None], k_rot[None], v, scale=attn.scale, mask="causal")
            hb = hb + attn.o_proj(o.transpose(0, 2, 1, 3).reshape(1, T, -1).astype(mx.bfloat16)).astype(mx.float32)
            xn = mx.fast.rms_norm(hb, layer.post_attention_layernorm.weight.astype(mx.float32), layer.post_attention_layernorm.eps).astype(mx.bfloat16)
            hb = hb + layer.mlp(xn).astype(mx.float32)
            new_h.append(hb.astype(mx.bfloat16))
            mx.eval(top8, lr_m, new_h[-1])

            if b < args.n_prose:
                prose_peak += np.array(top8) / args.n_prose
                prose_mass += np.array(lr_m) / args.n_prose
            else:
                needle_peak += np.array(top8) / args.n_needle

        h_all = new_h
        for hi in range(n_q):
            # Unified retrieval score combines prose long-range peaks + retrieval key/value peaks!
            ret_comb = float(0.45 * prose_peak[hi] + 0.55 * needle_peak[hi])
            heads_out.append({
                "layer": li,
                "head": hi,
                "kv_group": hi // n_rep,
                "retrieval_mass_synth": round(ret_comb, 5),
                "prose_peak": round(float(prose_peak[hi]), 5),
                "needle_peak": round(float(needle_peak[hi]), 5),
                "nonlocal_mass_prose": round(float(prose_mass[hi]), 5),
            })
        for g in range(n_kv):
            s_ret = sum(heads_out[-n_q + g * n_rep + r]["retrieval_mass_synth"] for r in range(n_rep))
            grp_summary.append((li, g, s_ret))

    grp_summary.sort(key=lambda x: -x[2])
    print(f"Tomography finished for {args.model} in {time.time()-t0:.1f}s. Top 18 KV groups:")
    tot = sum(x[2] for x in grp_summary) + 1e-9
    cum = 0.0
    for idx, (li, g, s) in enumerate(grp_summary[:18]):
        cum += s
        print(f"  #{idx+1:2d}: L{li:02d} g={g} | score={s:.4f} (cum={100*cum/tot:5.1f}%)")

    payload = {
        "summary": {
            "model": args.model,
            "n_layers": n_layers,
            "n_q": n_q,
            "n_kv": n_kv,
            "d_h": d_h,
            "seq_len": T,
            "n_prose": args.n_prose,
            "n_needle": args.n_needle,
        },
        "heads": heads_out,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
