"""Learned strictly-causal L1-exit admission gate for PALIMPSEST-LM (Phase-5 X2).

Key upgrades over v1:
  1. ZERO extra persistent memory (0 MiB S_adm, 0 MiB external novelty bank):
     uses ONLY (k_norm[t-1], k_norm[t], k_norm[t+1], v_norm[t]) plus local-window
     cosine novelty and norm scalars — ALL legally available inside L1 before token t
     exits at t + W (strictly causal!).
  2. 3-token local context (t-1, t, t+1) captures BOTH induction-head pairs ('Mein'->'Land')
     AND multi-token passkeys/numbers ('1','8','8','8','3','3','3') cohesively.
  3. Trained on retrieval-head-weighted, sink-subtracted target:
       y_sel(t) = max_{q >= t+W, h in g} [ w_ret(h) * max(0, A(q,t) - 2*mean_q A(q,t)) ]
     eliminating secondary attention sinks (',', '.', '.@', '-') from flooding L2_ep.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np


FEAT_SCALARS = 6  # [log||k_t||, log||v_t||, log||k_{t-1}||, log||k_{t+1}||, cos(k_t,k_{t-1}), cos(k_t,k_{t+1})]


def build_l1_exit_features(
    k_raw: mx.array,  # (G, L, d) float32 — full L1+chunk buffer (chronological)
    v: mx.array,      # (G, L, d) float32
    n_exit: int,      # number of leading tokens exiting L1 (n_exit <= L - 1 when W >= 1)
) -> mx.array:
    """Construct (G, n_exit, 4*d + FEAT_SCALARS) strictly causal features at L1 exit time.

    Every exiting token i in [0..n_exit-1] has i+1 < L (still inside L1 since W >= 1),
    so (t-1, t, t+1) is 100% strictly causal with ZERO extra state tensors.
    """
    G, L, d = k_raw.shape
    assert n_exit >= 1 and L >= n_exit
    k_norm = mx.sqrt(mx.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-8)
    v_norm = mx.sqrt(mx.sum(v * v, axis=-1, keepdims=True) + 1e-8)
    kn = k_raw / k_norm
    vn = v / v_norm

    # Pad 1 token on left and right for safe slicing of [i-1, i, i+1]
    kn_pad = mx.concatenate([mx.zeros((G, 1, d), dtype=mx.float32), kn, mx.zeros((G, 1, d), dtype=mx.float32)], axis=1)
    kn_val_pad = mx.concatenate([mx.ones((G, 1, 1), dtype=mx.float32), k_norm, mx.ones((G, 1, 1), dtype=mx.float32)], axis=1)

    kn_prev = kn_pad[:, 0:n_exit, :]
    kn_curr = kn_pad[:, 1 : 1 + n_exit, :]
    kn_next = kn_pad[:, 2 : 2 + n_exit, :]
    vn_curr = vn[:, :n_exit, :]

    lk_prev = mx.log(kn_val_pad[:, 0:n_exit, 0] + 1e-3)
    lk_curr = mx.log(kn_val_pad[:, 1 : 1 + n_exit, 0] + 1e-3)
    lk_next = mx.log(kn_val_pad[:, 2 : 2 + n_exit, 0] + 1e-3)
    lv_curr = mx.log(v_norm[:, :n_exit, 0] + 1e-3)
    cos_prev = mx.sum(kn_curr * kn_prev, axis=-1)
    cos_next = mx.sum(kn_curr * kn_next, axis=-1)

    scalars = mx.stack([lk_curr, lv_curr, lk_prev, lk_next, cos_prev, cos_next], axis=-1)  # (G, n_exit, 6)
    return mx.concatenate([kn_curr, vn_curr, kn_prev, kn_next, scalars], axis=-1)  # (G, n_exit, 4*d + 6)


# Keep backward-compatible helper name for legacy v1 checkpoints if needed
def build_causal_gate_features(
    k_raw: mx.array,
    v: mx.array,
    nov: mx.array,
    inn: mx.array,
    prev_k_norm: Optional[mx.array] = None,
    prev_nov: Optional[mx.array] = None,
    prev_inn: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    G, C, d = k_raw.shape
    k_norm_val = mx.sqrt(mx.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-8)
    v_norm_val = mx.sqrt(mx.sum(v * v, axis=-1, keepdims=True) + 1e-8)
    kn = k_raw / k_norm_val
    vn = v / v_norm_val
    if prev_k_norm is None:
        prev_k_norm = mx.zeros((G, 1, d), dtype=mx.float32)
    if prev_nov is None:
        prev_nov = mx.ones((G, 1), dtype=mx.float32)
    if prev_inn is None:
        prev_inn = mx.zeros((G, 1), dtype=mx.float32)
    if C > 1:
        kn_prev = mx.concatenate([prev_k_norm, kn[:, :-1, :]], axis=1)
        nov_prev = mx.concatenate([prev_nov, nov[:, :-1]], axis=1)
        inn_prev = mx.concatenate([prev_inn, inn[:, :-1]], axis=1)
    else:
        kn_prev, nov_prev, inn_prev = prev_k_norm, prev_nov, prev_inn
    scalars = mx.stack(
        [
            mx.log(k_norm_val[:, :, 0] + 1e-3),
            mx.log(v_norm_val[:, :, 0] + 1e-3),
            nov,
            mx.log(inn + 1e-3),
            inn / (v_norm_val[:, :, 0] + 1e-3),
            nov_prev,
            mx.log(inn_prev + 1e-3),
            nov * mx.log1p(mx.maximum(inn, 0.0)),
        ],
        axis=-1,
    )
    return mx.concatenate([kn, vn, kn_prev, scalars], axis=-1), kn[:, -1:, :], nov[:, -1:], inn[:, -1:]


@dataclass
class LayerAdmissionGate:
    """Per-layer, per-KV-group 2-layer MLP scoring causal L1-exit admission utility."""

    w1: mx.array       # (G, in_dim, hid) float32
    b1: mx.array       # (G, hid) float32
    w2: mx.array       # (G, hid) float32
    b2: mx.array       # (G,) float32
    sc_mean: mx.array  # (G, n_scalars) float32
    sc_std: mx.array   # (G, n_scalars) float32
    version: int = 2   # 2 = zero-state L1-exit 3-token features; 1 = legacy S_adm features

    def score(self, feats: mx.array) -> mx.array:
        """feats: (G, M, in_dim) -> scores (G, M) float32."""
        n_sc = self.sc_mean.shape[-1]
        d_vec = feats.shape[-1] - n_sc
        kv_part = feats[:, :, :d_vec]
        sc_part = (feats[:, :, d_vec:] - self.sc_mean[:, None, :]) / self.sc_std[:, None, :]
        x = mx.concatenate([kv_part, sc_part], axis=-1)
        h = nn.silu(mx.matmul(x, self.w1) + self.b1[:, None, :])
        return mx.sum(h * self.w2[:, None, :], axis=-1) + self.b2[:, None]


def save_admission_gates(gates: list[LayerAdmissionGate], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"version": np.array([gates[0].version], dtype=np.int32)}
    for li, g in enumerate(gates):
        arrays[f"L{li:02d}.w1"] = np.array(g.w1, dtype=np.float32)
        arrays[f"L{li:02d}.b1"] = np.array(g.b1, dtype=np.float32)
        arrays[f"L{li:02d}.w2"] = np.array(g.w2, dtype=np.float32)
        arrays[f"L{li:02d}.b2"] = np.array(g.b2, dtype=np.float32)
        arrays[f"L{li:02d}.sc_mean"] = np.array(g.sc_mean, dtype=np.float32)
        arrays[f"L{li:02d}.sc_std"] = np.array(g.sc_std, dtype=np.float32)
    np.savez(path, **arrays)


def load_admission_gates(path: Path, n_layers: int) -> list[LayerAdmissionGate]:
    data = np.load(path)
    ver = int(data["version"][0]) if "version" in data else 1
    gates = []
    for li in range(n_layers):
        gates.append(
            LayerAdmissionGate(
                w1=mx.array(data[f"L{li:02d}.w1"]),
                b1=mx.array(data[f"L{li:02d}.b1"]),
                w2=mx.array(data[f"L{li:02d}.w2"]),
                b2=mx.array(data[f"L{li:02d}.b2"]),
                sc_mean=mx.array(data[f"L{li:02d}.sc_mean"]),
                sc_std=mx.array(data[f"L{li:02d}.sc_std"]),
                version=ver,
            )
        )
    return gates
