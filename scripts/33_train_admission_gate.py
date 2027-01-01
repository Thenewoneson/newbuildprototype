"""Train strictly-causal zero-state L1-exit admission gates (v2) from frozen teacher attention.

Upgrades over v1:
  - Uses ONLY (k_norm[t-1], k_norm[t], k_norm[t+1], v_norm[t]) + 6 scalar norm/cosine features
    legally available inside L1 before token t exits -> 0 MiB S_adm, 0 MiB novelty bank!
  - Trains against sink-subtracted, retrieval-head-weighted selective long-range attention:
      y_sel(t) = max_{q >= t+W, h in g} [ w_ret(h) * max(0, A(q,t) - 2 * mean_q A(q,t)) ]
    preventing secondary attention sinks (',', '.', '.@', '-') from flooding L2_ep.
  - Strictly disjoint training set: wikitext-2 TRAIN split + synthetic retrieval tasks using
    training-only vocabulary/templates disjoint from palimpsest/mlx_x0/ruler.py.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/33_train_admission_gate.py \
      --model Qwen/Qwen2.5-1.5B --head-profiles reports/head_profiles.json \
      --out runs/phase5_1p5b/adm_gates_v2.npz
"""

from __future__ import annotations

import argparse
import json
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

from palimpsest.mlx_x0.admission_gate import (
    FEAT_SCALARS,
    LayerAdmissionGate,
    build_l1_exit_features,
    save_admission_gates,
)


def build_disjoint_train_sequences(tokenizer, n_prose: int, n_needle: int, seq_len: int, seed: int = 202) -> np.ndarray:
    """Build (N, seq_len) int32 training sequences strictly from wikitext-2 TRAIN split + synthetic tasks."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    articles: list[str] = []
    buf: list[str] = []
    for row in ds:
        line = row["text"]
        if line.startswith(" = ") and not line.startswith(" = = ") and buf:
            txt = "".join(buf)
            if len(txt) > 2000:
                articles.append(txt)
            buf = [line]
        else:
            buf.append(line)
    if buf:
        txt = "".join(buf)
        if len(txt) > 2000:
            articles.append(txt)

    rng = random.Random(seed)
    rng.shuffle(articles)

    seqs: list[list[int]] = []
    art_idx = 0
    for _ in range(n_prose):
        toks: list[int] = []
        while len(toks) < seq_len and art_idx < len(articles):
            toks.extend(tokenizer.encode(articles[art_idx], add_special_tokens=False))
            art_idx += 1
        if len(toks) >= seq_len:
            seqs.append(toks[:seq_len])

    # Training-only vocabulary strictly disjoint from palimpsest/mlx_x0/ruler.py
    adjs = ["amber", "cobalt", "velvet", "granite", "copper", "scarlet", "cedar", "quartz", "indigo", "pewter", "linen", "topaz"]
    nouns = ["harbor", "lantern", "compass", "orchard", "beacon", "foundry", "meadow", "quarry", "terrace", "citadel", "anvil", "glacier"]
    vars_tr = [("ALPHA", "BETA", "GAMMA", "DELTA"), ("NODE_1", "NODE_2", "NODE_3", "NODE_4")]

    for ni in range(n_needle):
        filler: list[int] = []
        while len(filler) < seq_len + 128:
            a = articles[(art_idx + ni * 5 + len(filler) // 400) % len(articles)]
            filler.extend(tokenizer.encode(a, add_special_tokens=False))

        kind = ni % 3
        if kind == 0:
            # Multi-key lookup (3-4 distinct entries)
            pairs, used = [], set()
            for _ in range(3):
                while True:
                    k_name = f"{rng.choice(adjs)}-{rng.choice(nouns)}"
                    if k_name not in used:
                        used.add(k_name)
                        break
                val = str(rng.randint(1000000, 9999999))
                pairs.append((k_name, val))
            q_lines = "\n" + "\n".join(f"Lookup: the serial entry for {k} is {v}." for k, v in pairs)
            q_toks = tokenizer.encode(q_lines, add_special_tokens=False)
            body = list(filler[: seq_len - len(q_toks)])
            for fi, (k, v) in enumerate(pairs):
                n_toks = tokenizer.encode(f"\nEntry: the serial entry for {k} is {v}.\n", add_special_tokens=False)
                pos = int(len(body) * (0.10 + 0.30 * fi + rng.uniform(-0.04, 0.04)))
                pos = max(32, min(len(body) - len(n_toks) - 32, pos))
                body[pos : pos + len(n_toks)] = n_toks
        elif kind == 1:
            # Multi-value single key (3 distinct values)
            k_name = f"{rng.choice(adjs)}-{rng.choice(nouns)}"
            vals = [str(rng.randint(100000, 999999)) for _ in range(3)]
            q_lines = f"\nSummary: all serial entries for {k_name} are {vals[0]}, {vals[1]}, {vals[2]}."
            q_toks = tokenizer.encode(q_lines, add_special_tokens=False)
            body = list(filler[: seq_len - len(q_toks)])
            for fi, v in enumerate(vals):
                n_toks = tokenizer.encode(f"\nEntry: one serial entry for {k_name} is {v}.\n", add_special_tokens=False)
                pos = int(len(body) * (0.12 + 0.30 * fi))
                pos = max(32, min(len(body) - len(n_toks) - 32, pos))
                body[pos : pos + len(n_toks)] = n_toks
        else:
            # Variable tracking chain
            v0, v1, v2, v3 = vars_tr[ni % len(vars_tr)]
            val = str(rng.randint(10000, 99999))
            q_toks = tokenizer.encode(f"\nResult: {v3} == {val}.", add_special_tokens=False)
            body = list(filler[: seq_len - len(q_toks)])
            hops = [f"\nSET {v0} := {val}.\n", f"\nSET {v1} := {v0}.\n", f"\nSET {v2} := {v1}.\n", f"\nSET {v3} := {v2}.\n"]
            for fi, htxt in enumerate(hops):
                n_toks = tokenizer.encode(htxt, add_special_tokens=False)
                pos = int(len(body) * (0.10 + 0.22 * fi))
                pos = max(32, min(len(body) - len(n_toks) - 32, pos))
                body[pos : pos + len(n_toks)] = n_toks

        seqs.append((body + q_toks)[:seq_len])

    return np.asarray(seqs, dtype=np.int32)


def train_layer_gate(
    feats_all: np.ndarray,   # (N, G, M, in_dim) float32
    y_all: np.ndarray,       # (N, G, M) float32 >= 0
    hid: int = 64,
    steps: int = 260,
    lr: float = 3e-3,
    seed: int = 0,
) -> tuple[LayerAdmissionGate, dict]:
    N, G, M, in_dim = feats_all.shape
    d_vec = in_dim - FEAT_SCALARS
    sc_g = np.transpose(feats_all[..., d_vec:], (1, 0, 2, 3)).reshape(G, -1, FEAT_SCALARS)
    sc_mean = sc_g.mean(axis=1).astype(np.float32)
    sc_std = np.maximum(sc_g.std(axis=1), 1e-3).astype(np.float32)

    X_np = feats_all.copy()
    X_np[..., d_vec:] = (X_np[..., d_vec:] - sc_mean[None, :, None, :]) / sc_std[None, :, None, :]
    X_mx = mx.array(X_np)
    Y_mx = mx.array(y_all)

    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(in_dim)
    params = {
        "w1": mx.array(rng.normal(0.0, scale, size=(G, in_dim, hid)).astype(np.float32)),
        "b1": mx.zeros((G, hid), dtype=mx.float32),
        "w2": mx.array(rng.normal(0.0, 1.0 / math.sqrt(hid), size=(G, hid)).astype(np.float32)),
        "b2": mx.full((G,), -2.0, dtype=mx.float32),
    }

    # Normalize Y per (seq, group) lightly so ranking focuses on true peaks
    y_max_s = mx.maximum(mx.max(Y_mx, axis=-1, keepdims=True), 0.05)
    y_norm = Y_mx / y_max_s
    p_list = mx.softmax(mx.log(y_norm + 1e-4) / 0.5, axis=-1)
    y_bin = mx.clip(Y_mx / 0.06, 0.0, 1.0)
    pos_w = mx.where(Y_mx > 0.025, 6.0, 1.0)

    def loss_fn(p, xb, yb, plb, pwb):
        h = nn.silu(mx.einsum("bgmi,gih->bgmh", xb, p["w1"]) + p["b1"][None, :, None, :])
        logits = mx.einsum("bgmh,gh->bgm", h, p["w2"]) + p["b2"][None, :, None]
        bce = nn.losses.binary_cross_entropy(logits, yb, with_logits=True, reduction="none")
        l_bce = mx.mean(bce * pwb)
        log_q = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        l_list = mx.mean(-mx.sum(plb * log_q, axis=-1))
        wd = 1e-4 * (mx.mean(p["w1"] * p["w1"]) + mx.mean(p["w2"] * p["w2"]))
        return l_bce + 0.40 * l_list + wd

    vg = mx.value_and_grad(loss_fn)
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.0)
    bs = min(8, N)
    loss_val = 0.0
    for step in range(steps):
        idx = mx.array(rng.integers(0, N, size=(bs,)), dtype=mx.int32)
        loss, grads = vg(params, X_mx[idx], y_bin[idx], p_list[idx], pos_w[idx])
        params = opt.apply_gradients(grads, params)
        if step % 25 == 0 or step == steps - 1:
            mx.eval(loss, params)
            loss_val = float(loss.item())

    h = nn.silu(mx.einsum("bgmi,gih->bgmh", X_mx[:6], params["w1"]) + params["b1"][None, :, None, :])
    sc = mx.einsum("bgmh,gh->bgm", h, params["w2"]) + params["b2"][None, :, None]
    mx.eval(sc)
    sc_np = np.array(sc)
    y_sub = y_all[:6]
    rec = []
    for b in range(sc_np.shape[0]):
        for g in range(G):
            true_top = set(np.argsort(-y_sub[b, g])[:32].tolist())
            pred_top = set(np.argsort(-sc_np[b, g])[:128].tolist())
            rec.append(len(true_top & pred_top) / 32.0)

    gate = LayerAdmissionGate(
        w1=params["w1"], b1=params["b1"], w2=params["w2"], b2=params["b2"],
        sc_mean=mx.array(sc_mean), sc_std=mx.array(sc_std), version=2,
    )
    return gate, {"loss": round(loss_val, 4), "rec32_at_128": round(float(np.mean(rec)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--head-profiles", default="", help="Optional head_profiles.json for retrieval-head weighting")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-prose", type=int, default=24)
    ap.add_argument("--n-needle", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--steps", type=int, default=260)
    args = ap.parse_args()

    t0 = time.time()
    model, tok = load(args.model)
    m = model.model
    n_layers = len(m.layers)
    n_q = m.layers[0].self_attn.n_heads
    n_kv = m.layers[0].self_attn.n_kv_heads
    d_h = int(getattr(m.layers[0].self_attn, "head_dim", model.args.hidden_size // n_q))
    n_rep = n_q // n_kv
    print(f"Loaded {args.model} ({n_layers}L, Hq={n_q}, Hkv={n_kv}, d={d_h}) in {time.time()-t0:.1f}s", flush=True)

    # Optional per-head retrieval weights from Phase-1 tomography
    head_w = np.ones((n_layers, n_kv, n_rep), dtype=np.float32)
    if args.head_profiles and Path(args.head_profiles).exists():
        hp = json.loads(Path(args.head_profiles).read_text())
        raw_ret = np.zeros((n_layers, n_kv, n_rep), dtype=np.float32)
        for h in hp["heads"]:
            l, hi = int(h["layer"]), int(h["head"])
            raw_ret[l, hi // n_rep, hi % n_rep] = float(h.get("retrieval_mass_synth", h.get("retrieval_mass", 0.0)))
        for l in range(n_layers):
            for g in range(n_kv):
                rmax = float(raw_ret[l, g].max())
                if rmax > 0.10:
                    # Strongly prioritize actual retrieval heads inside retrieval KV groups!
                    head_w[l, g] = 0.15 + 0.85 * (raw_ret[l, g] / rmax)
        print(f"Loaded retrieval-head weights from {args.head_profiles}", flush=True)

    seqs_np = build_disjoint_train_sequences(tok, args.n_prose, args.n_needle, args.seq_len)
    N, T = seqs_np.shape
    W = args.window
    print(f"Built {N} disjoint train sequences ({args.n_prose} prose + {args.n_needle} retrieval) x T={T}", flush=True)

    h_all = [m.embed_tokens(mx.array(seqs_np[b : b + 1])).astype(mx.bfloat16) for b in range(N)]
    mx.eval(*h_all)

    pos = mx.arange(T, dtype=mx.int32)
    gates: list[LayerAdmissionGate] = []

    for li, layer in enumerate(m.layers):
        t_l = time.time()
        attn = layer.self_attn
        hw = mx.array(head_w[li])[:, :, None]  # (G, n_rep, 1)
        feats_list, y_list, new_h_all = [], [], []
        for b in range(N):
            hb = h_all[b].astype(mx.float32)
            x = mx.fast.rms_norm(hb, layer.input_layernorm.weight.astype(mx.float32), layer.input_layernorm.eps).astype(mx.bfloat16)
            q_raw = attn.q_proj(x).astype(mx.float32).reshape(1, T, n_q, d_h).transpose(0, 2, 1, 3)
            k_raw = attn.k_proj(x).astype(mx.float32).reshape(1, T, n_kv, d_h).transpose(0, 2, 1, 3)
            v = attn.v_proj(x).astype(mx.float32).reshape(1, T, n_kv, d_h).transpose(0, 2, 1, 3)
            q_rot = attn.rope(q_raw)[0]
            k_rot = attn.rope(k_raw)[0]
            v0 = v[0]

            qg = q_rot.reshape(n_kv, n_rep, T, d_h)
            a_max = mx.zeros((n_kv, n_rep, T), dtype=mx.float32)
            a_sum = mx.zeros((n_kv, n_rep, T), dtype=mx.float32)
            a_cnt = mx.maximum((T - W - pos).astype(mx.float32), 1.0)[None, None, :]
            outs = []
            for c0 in range(0, T, 256):
                c1 = min(c0 + 256, T)
                sc = mx.matmul(qg[:, :, c0:c1, :], k_rot[:, None].transpose(0, 1, 3, 2)) * (d_h ** -0.5)
                qp = pos[c0:c1, None]
                kp = pos[None, :]
                A = mx.softmax(mx.where((kp <= qp)[None, None], sc, -1e9), axis=-1)
                outs.append(mx.matmul(A, v0[:, None]).reshape(n_q, c1 - c0, d_h))
                lr = (qp >= kp + W) & (kp >= 4)
                a_lr = mx.where(lr[None, None], A, 0.0)
                a_max = mx.maximum(a_max, mx.max(a_lr, axis=2))
                a_sum = a_sum + mx.sum(a_lr, axis=2)

            # Sink-subtracted, retrieval-head-weighted selective peak attention!
            a_mean = a_sum / a_cnt
            y_sel = mx.max(hw * mx.maximum(a_max - 2.0 * a_mean, 0.0), axis=1)  # (G, T)

            o = mx.concatenate(outs, axis=1).transpose(1, 0, 2).reshape(1, T, -1).astype(mx.bfloat16)
            hb = hb + attn.o_proj(o).astype(mx.float32)
            xn = mx.fast.rms_norm(hb, layer.post_attention_layernorm.weight.astype(mx.float32), layer.post_attention_layernorm.eps).astype(mx.bfloat16)
            mid = (nn.silu(layer.mlp.gate_proj(xn).astype(mx.float32)) * layer.mlp.up_proj(xn).astype(mx.float32)).astype(mx.bfloat16)
            hb = hb + layer.mlp.down_proj(mid).astype(mx.float32)
            new_h_all.append(hb.astype(mx.bfloat16))

            # Exact zero-state L1-exit 3-token features (identical to runtime X0LayerState v2!)
            feats_full = build_l1_exit_features(k_raw[0], v0, T)  # (G, T, 4*d + 6)
            mx.eval(feats_full, y_sel, new_h_all[-1])
            feats_list.append(np.array(feats_full[:, 4 : T - W, :], dtype=np.float32))
            y_list.append(np.array(y_sel[:, 4 : T - W], dtype=np.float32))

        h_all = new_h_all
        gate, info = train_layer_gate(np.stack(feats_list, 0), np.stack(y_list, 0), hid=args.hid, steps=args.steps, seed=li)
        gates.append(gate)
        print(f"L{li:02d}: loss={info['loss']:.4f} rec32@128={info['rec32_at_128']:.3f} ({time.time()-t_l:.1f}s)", flush=True)

    out_path = Path(args.out)
    save_admission_gates(gates, out_path)
    print(f"Saved {len(gates)} v2 zero-state admission gates to {out_path} in {time.time()-t0:.1f}s total", flush=True)


if __name__ == "__main__":
    main()
