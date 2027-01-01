"""Certified Epsilon-Exact Adaptive Attention & Zero-Drop Value Moment Residuals.

Implements Theorem 1 & Theorem 2 of HorizonKV v0.6.0:
  - Per-block Box-intersection-Ball upper bound `U_b` + exact Jensen lower bound `L_b^J`
    on the block partition function `Z_b = sum_{i in b} exp(s * q.k_i)`.
  - Zero-Drop Value Moment Residual: pruned cold blocks are NEVER dropped to zero; every
    pruned block `b` contributes `(Z_b^tilde, v_bar_b)` directly from its compact moment-box
    record (`4*D + 10` bytes per `B`-token block) without reading its full KV block from NVMe.
  - Exact Deterministic Output L2 Error Certificate:
      `||o_exact - o_hat||_2 <= (1 / Z_tot^min) * sum_{b in P} [ Z_b^max * rho_v_b + dZ_b * ||v_bar_b - o_hat||_2 ]`
  - Value-Aware Adaptive Selection: greedily fetches cold blocks in descending order of
    per-block certified error contribution `p_b = Z_b^max * rho_v_b + dZ_b * ||v_bar_b - o_hat||_2`
    until the certified error bound `<= eps_out` (or `max_blocks` is reached).
    Sharp retrieval heads stop in a handful of blocks; diffuse / dense-code heads never break!

Accelerated by native Zig SIMD (`horizonkv/_native/hkv_eps.zig`) with bit-exact NumPy fallback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from horizonkv.native import (
    native_eps_accumulate_value_residual,
    native_eps_score_moment_boxes,
)

_FP16_MIN_POS = np.float64(np.finfo(np.float16).tiny)


def _fp16_scale_ceil(amax: np.ndarray | float) -> np.ndarray:
    a64 = np.asarray(amax, dtype=np.float64)
    raw = np.maximum(a64 / 127.0, _FP16_MIN_POS).astype(np.float16)
    for _ in range(4):
        under = (raw.astype(np.float64) * 127.0) < a64
        if not np.any(under):
            break
        raw = np.where(under, np.nextafter(raw, np.float16(np.inf)), raw)
    return raw


def _fp16_ceil(x: np.ndarray | float) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    h = x64.astype(np.float16)
    return np.where(h.astype(np.float64) < x64, np.nextafter(h, np.float16(np.inf)), h)


def moment_box_dtype(dim: int) -> np.dtype:
    """Exact packed binary layout matching `horizonkv/_native/hkv_eps.zig` (`4*dim + 10` bytes)."""
    d = int(dim)
    return np.dtype(
        [
            ("k_min", np.int8, (d,)),
            ("k_max", np.int8, (d,)),
            ("k_mu", np.int8, (d,)),
            ("v_bar", np.int8, (d,)),
            ("k_scale", "<f2"),
            ("r_k", "<f2"),
            ("v_scale", "<f2"),
            ("rho_v", "<f2"),
            ("n_tok", "<u2"),
        ],
        align=False,
    )


def pack_moment_boxes(
    k_blocks: np.ndarray,
    v_blocks: np.ndarray,
    n_tok_per_block: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build certified moment-box records from `(N_b, B, D)` cold key & value blocks.

    Guarantees:
      - `k_min * k_scale <= k_i <= k_max * k_scale` coordinate-wise (exact ceiling/floor int8).
      - `max_i ||k_i - k_mu * k_scale||_2 <= r_k` (exact fp16 ceil around quantized `k_mu`).
      - `max_i ||v_i - v_bar * v_scale||_2 <= rho_v` (exact fp16 ceil around quantized `v_bar`).
    """
    k64 = np.asarray(k_blocks, dtype=np.float64)
    v64 = np.asarray(v_blocks, dtype=np.float64)
    if k64.ndim != 3 or v64.shape != k64.shape:
        raise ValueError(f"Expected matching (N_b, B, D) blocks, got K={k64.shape}, V={v64.shape}")
    nb, bsz, dim = k64.shape
    dt = moment_box_dtype(dim)
    out = np.zeros((nb,), dtype=dt)
    if nb == 0:
        return out

    if n_tok_per_block is None:
        ntok = np.full((nb,), bsz, dtype=np.uint16)
    else:
        ntok = np.asarray(n_tok_per_block, dtype=np.uint16).reshape(nb)

    for b in range(nb):
        n = int(ntok[b])
        if n <= 0 or n > bsz:
            raise ValueError(f"Invalid block token count {n} for block_size={bsz}")
        kb = k64[b, :n, :]
        vb = v64[b, :n, :]

        # Exact outer box [k_min, k_max] + quantized mean key k_mu
        k_lo = kb.min(axis=0)
        k_hi = kb.max(axis=0)
        k_mean = kb.mean(axis=0)
        k_amax = float(max(np.abs(k_lo).max(), np.abs(k_hi).max(), 0.0))
        k_sc_f16 = _fp16_scale_ceil(k_amax)
        k_sc = float(k_sc_f16)
        k_min_i8 = np.clip(np.floor(k_lo / k_sc), -127.0, 127.0).astype(np.int8)
        k_max_i8 = np.clip(np.ceil(k_hi / k_sc), -127.0, 127.0).astype(np.int8)
        k_mu_i8 = np.clip(np.rint(k_mean / k_sc), -127.0, 127.0).astype(np.int8)
        mu_hat = k_mu_i8.astype(np.float64) * k_sc
        r_k = float(_fp16_ceil(np.linalg.norm(kb - mu_hat[None, :], axis=-1).max()))

        # Quantized mean value v_bar + exact value dispersion radius rho_v around v_bar_hat
        v_mean = vb.mean(axis=0)
        v_amax = float(np.abs(v_mean).max())
        v_sc_f16 = _fp16_scale_ceil(v_amax)
        v_sc = float(v_sc_f16)
        v_bar_i8 = np.clip(np.rint(v_mean / v_sc), -127.0, 127.0).astype(np.int8)
        v_bar_hat = v_bar_i8.astype(np.float64) * v_sc
        rho_v = float(_fp16_ceil(np.linalg.norm(vb - v_bar_hat[None, :], axis=-1).max()))

        out[b]["k_min"] = k_min_i8
        out[b]["k_max"] = k_max_i8
        out[b]["k_mu"] = k_mu_i8
        out[b]["v_bar"] = v_bar_i8
        out[b]["k_scale"] = k_sc_f16
        out[b]["r_k"] = np.float16(r_k)
        out[b]["v_scale"] = v_sc_f16
        out[b]["rho_v"] = np.float16(rho_v)
        out[b]["n_tok"] = np.uint16(n)
    return out


def score_moment_boxes(
    q: np.ndarray,
    boxes: np.ndarray,
    attn_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return certified `(ub_scaled, jensen_lb_scaled, rho_v)` for every moment box in `boxes`."""
    q_f32 = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
    dim = int(q_f32.size)
    nb = int(boxes.shape[0])
    if nb == 0:
        e = np.empty((0,), dtype=np.float64)
        return e, e.copy(), e.copy()

    raw_u8 = np.ascontiguousarray(boxes).view(np.uint8)
    stride = int(boxes.dtype.itemsize)
    nat = native_eps_score_moment_boxes(q_f32, raw_u8, stride, nb, float(attn_scale))
    if nat is not None:
        return nat

    # Bit-exact NumPy fallback matching `hkv_eps.zig:scoreMomentBoxes`
    q_pos = np.maximum(q_f32, np.float32(0.0))
    q_neg = np.minimum(q_f32, np.float32(0.0))
    q_l2 = float(np.linalg.norm(q_f32.astype(np.float64)))
    c_d = float((dim + 4) * (2.0 ** -22))

    k_min = boxes["k_min"].astype(np.float32)
    k_max = boxes["k_max"].astype(np.float32)
    k_mu = boxes["k_mu"].astype(np.float32)
    k_sc = boxes["k_scale"].astype(np.float64)
    r_k = boxes["r_k"].astype(np.float64)
    rho_v = boxes["rho_v"].astype(np.float64)

    box_ub_raw = (k_max @ q_pos + k_min @ q_neg).astype(np.float64)
    box_l2 = np.linalg.norm(np.maximum(np.abs(k_min), np.abs(k_max)), axis=-1).astype(np.float64)
    ub_box = box_ub_raw * k_sc + c_d * q_l2 * box_l2 * k_sc

    mu_dot = (k_mu @ q_f32).astype(np.float64) * k_sc
    mu_l2 = np.linalg.norm(k_mu, axis=-1).astype(np.float64) * k_sc
    mu_margin = c_d * q_l2 * mu_l2
    ub_ball = mu_dot + q_l2 * r_k + mu_margin

    ub_tight = np.minimum(ub_box, ub_ball)
    mu_quant_err = 0.5 * math.sqrt(dim) * k_sc * q_l2
    jensen_lb = np.minimum(ub_tight, mu_dot - mu_margin - mu_quant_err)

    return float(attn_scale) * ub_tight, float(attn_scale) * jensen_lb, rho_v


def accumulate_value_residual(
    boxes: np.ndarray,
    pruned_ids: np.ndarray,
    w_tilde: np.ndarray,
) -> np.ndarray:
    """Compute `sum_{b in pruned} w_tilde[b] * v_bar[b]` directly from packed moment boxes."""
    dim = int(boxes.dtype["v_bar"].shape[0])
    pids = np.ascontiguousarray(pruned_ids, dtype=np.int32).reshape(-1)
    wt = np.ascontiguousarray(w_tilde, dtype=np.float64).reshape(-1)
    if pids.size == 0:
        return np.zeros((dim,), dtype=np.float64)

    raw_u8 = np.ascontiguousarray(boxes).view(np.uint8)
    stride = int(boxes.dtype.itemsize)
    nat = native_eps_accumulate_value_residual(raw_u8, stride, dim, pids, wt)
    if nat is not None:
        return nat

    v_bar = boxes["v_bar"][pids].astype(np.float64)
    v_sc = boxes["v_scale"][pids].astype(np.float64)
    return (wt * v_sc) @ v_bar


@dataclass(frozen=True)
class CertifiedEpsResult:
    output: np.ndarray
    selected_blocks: np.ndarray
    n_fetched_blocks: int
    n_total_cold_blocks: int
    certified_l2_bound: float
    certified_tail_mass_bound: float
    used_residual: bool


def certified_eps_exact_attention(
    q: np.ndarray,
    boxes: np.ndarray,
    fetch_block_kv: Callable[[int], tuple[np.ndarray, np.ndarray]],
    *,
    attn_scale: Optional[float] = None,
    hot_k: Optional[np.ndarray] = None,
    hot_v: Optional[np.ndarray] = None,
    eps_out: float = 1e-2,
    min_blocks: int = 0,
    max_blocks: Optional[int] = None,
    batch_fetch_step: int = 4,
    use_value_residual: bool = True,
) -> CertifiedEpsResult:
    """Single-query Certified Epsilon-Exact Adaptive Attention with Zero-Drop Value Moment Residual.

    Adapts the number of fetched cold blocks per head automatically:
      1. Computes certified Box-cap-Ball `U_b` and Jensen lower bound `L_b^J` for every cold block.
      2. Forms the current moment-residual estimate `o_hat` using exact hot tokens + fetched blocks
         + `(Z_b^tilde, v_bar_b)` for all pruned blocks.
      3. Evaluates the exact Theorem 2 output L2 error certificate `E_cert`.
      4. Greedily fetches cold blocks in descending order of per-block certified error contribution
         `p_b = Z_b^max * rho_v_b + dZ_b * ||v_bar_b - o_hat||_2` until `E_cert <= eps_out`
         (or `max_blocks` is reached).
    """
    q_f64 = np.asarray(q, dtype=np.float64).reshape(-1)
    dim = int(q_f64.size)
    scale = (1.0 / math.sqrt(dim)) if attn_scale is None else float(attn_scale)
    nb = int(boxes.shape[0])

    # Exact hot-set contribution in stable log-sum-exp space
    hot_scores = np.empty((0,), dtype=np.float64)
    hot_v64 = np.empty((0, dim), dtype=np.float64)
    if hot_k is not None and hot_v is not None and hot_k.shape[0] > 0:
        hk = np.asarray(hot_k, dtype=np.float64)
        hot_v64 = np.asarray(hot_v, dtype=np.float64)
        hot_scores = (hk @ q_f64) * scale

    if nb == 0:
        if hot_scores.size == 0:
            return CertifiedEpsResult(
                output=np.zeros((dim,), dtype=np.float32),
                selected_blocks=np.empty((0,), dtype=np.int32),
                n_fetched_blocks=0,
                n_total_cold_blocks=0,
                certified_l2_bound=0.0,
                certified_tail_mass_bound=0.0,
                used_residual=False,
            )
        m = float(hot_scores.max())
        w = np.exp(hot_scores - m)
        out = (w @ hot_v64) / float(w.sum())
        return CertifiedEpsResult(
            output=out.astype(np.float32),
            selected_blocks=np.empty((0,), dtype=np.int32),
            n_fetched_blocks=0,
            n_total_cold_blocks=0,
            certified_l2_bound=0.0,
            certified_tail_mass_bound=0.0,
            used_residual=False,
        )

    ub_s, lb_s, rho_v = score_moment_boxes(q_f64.astype(np.float32), boxes, scale)
    ntok = boxes["n_tok"].astype(np.float64)
    v_bar_all = boxes["v_bar"].astype(np.float64) * boxes["v_scale"].astype(np.float64)[:, None]

    # Common numerical shift `m_ref` across hot set and all cold upper bounds (prevents overflow)
    m_ref = float(ub_s.max())
    if hot_scores.size > 0:
        m_ref = max(m_ref, float(hot_scores.max()))

    if hot_scores.size > 0:
        hw = np.exp(hot_scores - m_ref)
        exact_den = float(hw.sum())
        exact_num = hw @ hot_v64
    else:
        exact_den = 0.0
        exact_num = np.zeros((dim,), dtype=np.float64)

    # Precompute shifted per-block partition bounds: Z_b^min <= Z_b <= Z_b^max
    # Use centroid weight Z_b^tilde = |b| * exp(s * q . mu_hat - m_ref) clamped to [Z_b^min, Z_b^max]:
    # dramatically tighter empirical estimate than 0.5*(Z_min + Z_max) while keeping Theorem 2 EXACT
    # via dZ_b = max(Z_b^max - Z_b^tilde, Z_b^tilde - Z_b^min)!
    k_mu_hat = boxes["k_mu"].astype(np.float64) * boxes["k_scale"].astype(np.float64)[:, None]
    cent_s = (k_mu_hat @ q_f64) * scale
    z_max = ntok * np.exp(np.clip(ub_s - m_ref, -700.0, 0.0))
    z_min = ntok * np.exp(np.clip(lb_s - m_ref, -700.0, 0.0))
    z_cent_raw = ntok * np.exp(np.clip(cent_s - m_ref, -700.0, 0.0))
    z_tilde = np.clip(z_cent_raw, z_min, z_max)
    dz = np.maximum(z_max - z_tilde, z_tilde - z_min)

    cap = nb if max_blocks is None else max(0, min(nb, int(max_blocks)))
    min_b = max(0, min(cap, int(min_blocks)))
    step = max(1, int(batch_fetch_step))

    fetched_mask = np.zeros((nb,), dtype=np.bool_)
    fetched_list: list[int] = []

    def _compute_estimate_and_cert() -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
        pruned_ids = np.flatnonzero(~fetched_mask).astype(np.int32)
        if pruned_ids.size == 0:
            o_hat = exact_num / max(exact_den, 1e-300)
            return o_hat, 0.0, 0.0, pruned_ids, np.empty((0,), dtype=np.float64)

        zp_max = float(z_max[pruned_ids].sum())
        zp_min = float(z_min[pruned_ids].sum())
        z_tot_min = max(exact_den + zp_min, 1e-300)
        tail_mass_ub = zp_max / max(exact_den + zp_max, 1e-300)

        if use_value_residual:
            wt = z_tilde[pruned_ids]
            res_den = float(wt.sum())
            res_num = accumulate_value_residual(boxes, pruned_ids, wt)
            den_hat = max(exact_den + res_den, 1e-300)
            o_hat = (exact_num + res_num) / den_hat

            # Theorem 2 linear bound + Theorem 2b exact self-normalized convex-hull cap:
            # Since o = (1 - a_P) o_{H U S} + a_P o_P with a_P in [a_min, a_max] <= 1,
            # ||o - o_hat||_2 is ALSO bounded by a_max * max_b(rho_v + ||v_bar - o_P_hat||)
            # + max(a_max - a_tilde, a_tilde - a_min) * ||o_{H U S} - o_P_hat||_2.
            diff_v = np.linalg.norm(v_bar_all[pruned_ids] - o_hat[None, :], axis=-1)
            per_blk_err = z_max[pruned_ids] * rho_v[pruned_ids] + dz[pruned_ids] * diff_v
            cert_linear = float(per_blk_err.sum()) / z_tot_min

            a_max = tail_mass_ub
            a_min = zp_min / max(exact_den + zp_min, 1e-300)
            a_tilde = res_den / den_hat
            da = max(a_max - a_tilde, a_tilde - a_min)
            if exact_den > 0.0 and res_den > 0.0:
                o_exact_part = exact_num / exact_den
                o_res_part = res_num / res_den
                part_gap = float(np.linalg.norm(o_exact_part - o_res_part))
                diff_v_res = np.linalg.norm(v_bar_all[pruned_ids] - o_res_part[None, :], axis=-1)
                cert_self_norm = a_max * float(np.max(rho_v[pruned_ids] + diff_v_res)) + da * part_gap
            else:
                cert_self_norm = a_max * float(np.max(rho_v[pruned_ids] + diff_v))
            cert_l2 = min(cert_linear, cert_self_norm)
        else:
            den_hat = max(exact_den, 1e-300)
            o_hat = exact_num / den_hat
            # Zero-drop certificate: min(Theorem 2 linear, Theorem 2b self-normalized convex-hull cap)
            diff_v = np.linalg.norm(v_bar_all[pruned_ids] - o_hat[None, :], axis=-1) + rho_v[pruned_ids]
            per_blk_err = z_max[pruned_ids] * diff_v
            cert_linear = float(per_blk_err.sum()) / z_tot_min
            cert_self_norm = tail_mass_ub * float(np.max(diff_v))
            cert_l2 = min(cert_linear, cert_self_norm)
        return o_hat, cert_l2, tail_mass_ub, pruned_ids, per_blk_err

    # Seed `min_blocks` highest hybrid-score blocks if requested
    if min_b > 0:
        rank_init = 0.35 * ub_s + 0.65 * cent_s
        init_order = np.argsort(-rank_init)[:min_b]
        for bid in init_order:
            bi = int(bid)
            bk, bv = fetch_block_kv(bi)
            bk64 = np.asarray(bk, dtype=np.float64)
            bv64 = np.asarray(bv, dtype=np.float64)
            bs = (bk64 @ q_f64) * scale
            bw = np.exp(bs - m_ref)
            exact_den += float(bw.sum())
            exact_num += bw @ bv64
            fetched_mask[bi] = True
            fetched_list.append(bi)

    o_hat, cert_l2, tail_mass_ub, pruned_ids, per_blk_err = _compute_estimate_and_cert()

    while cert_l2 > float(eps_out) and len(fetched_list) < cap and pruned_ids.size > 0:
        take = min(step, cap - len(fetched_list), int(pruned_ids.size))
        if take >= int(pruned_ids.size):
            pick_local = np.arange(int(pruned_ids.size))
        else:
            pick_local = np.argpartition(-per_blk_err, take - 1)[:take]
        # Fetch selected highest-error-contribution blocks
        for loc in pick_local:
            bi = int(pruned_ids[int(loc)])
            bk, bv = fetch_block_kv(bi)
            bk64 = np.asarray(bk, dtype=np.float64)
            bv64 = np.asarray(bv, dtype=np.float64)
            bs = (bk64 @ q_f64) * scale
            bw = np.exp(bs - m_ref)
            exact_den += float(bw.sum())
            exact_num += bw @ bv64
            fetched_mask[bi] = True
            fetched_list.append(bi)
        o_hat, cert_l2, tail_mass_ub, pruned_ids, per_blk_err = _compute_estimate_and_cert()

    return CertifiedEpsResult(
        output=o_hat.astype(np.float32),
        selected_blocks=np.asarray(fetched_list, dtype=np.int32),
        n_fetched_blocks=len(fetched_list),
        n_total_cold_blocks=nb,
        certified_l2_bound=float(cert_l2),
        certified_tail_mass_bound=float(tail_mass_ub),
        used_residual=bool(use_value_residual and pruned_ids.size > 0),
    )


def allocate_adaptive_head_blocks(
    q_heads: np.ndarray,
    boxes_per_group: list[np.ndarray],
    hot_k_per_group: list[np.ndarray],
    *,
    mu_k_per_group: Optional[list[np.ndarray]] = None,
    attn_scale: float,
    avg_blocks_per_head: int = 16,
    min_blocks_per_head: int = 4,
    max_blocks_per_head: Optional[int] = None,
) -> list[np.ndarray]:
    """Allocate a fixed total per-layer block budget adaptively across all `H_q` query heads.

    Guarantees at least `min_blocks_per_head` blocks per head (preventing starvation) while
    giving diffuse / high-entropy heads up to `max_blocks_per_head` blocks by taking unused
    slots from sharp hot-window heads, ranked by hot-normalized value-aware cold priority.
    """
    q32 = np.asarray(q_heads, dtype=np.float32)
    h_q, dim = int(q32.shape[0]), int(q32.shape[1])
    h_kv = len(boxes_per_group)
    if h_kv == 0 or h_q == 0:
        return []
    n_rep = h_q // h_kv
    nb = int(boxes_per_group[0].shape[0])
    if nb == 0:
        return [np.empty((0,), dtype=np.int32) for _ in range(h_q)]

    max_b = nb if max_blocks_per_head is None else min(nb, int(max_blocks_per_head))
    min_b = max(0, min(max_b, int(min_blocks_per_head), int(avg_blocks_per_head)))
    total_budget = min(h_q * max_b, max(h_q * min_b, h_q * int(avg_blocks_per_head)))

    selected_sets: list[set[int]] = [set() for _ in range(h_q)]
    extra_candidates: list[tuple[float, int, int]] = []

    for g in range(h_kv):
        boxes = boxes_per_group[g]
        kh = np.asarray(hot_k_per_group[g], dtype=np.float32)
        mu_k = mu_k_per_group[g].astype(np.float64) if mu_k_per_group is not None else None
        k_mu_hat = boxes["k_mu"].astype(np.float64) * boxes["k_scale"].astype(np.float64)[:, None]
        ntok = boxes["n_tok"].astype(np.float64)

        for r in range(n_rep):
            hi = g * n_rep + r
            q = q32[hi]
            q64 = q.astype(np.float64)
            q_mu_k = float(q64 @ mu_k) * attn_scale if mu_k is not None else 0.0
            ub_c, _, rho_v = score_moment_boxes(q, boxes, attn_scale)
            ub_s = ub_c + q_mu_k
            cent_s = (k_mu_hat @ q64) * attn_scale + q_mu_k
            rank_s = 0.35 * ub_s + 0.65 * cent_s

            if kh.shape[0] > 0:
                sc_h = (kh @ q).astype(np.float64) * attn_scale
                m_h = float(sc_h.max())
                z_h = float(np.exp(sc_h - m_h).sum())
            else:
                m_h = float(rank_s.max())
                z_h = 1.0

            # Seed mandatory per-head floor
            order = np.argsort(-rank_s)
            for bi in order[:min_b]:
                selected_sets[hi].add(int(bi))

            # Score remaining blocks by hot-normalized value-weighted importance
            rel_z = ntok * np.exp(np.clip(rank_s - m_h, -50.0, 20.0)) / max(z_h, 1e-12)
            prio = rel_z * (rho_v + 0.25)
            for bi in order[min_b:]:
                b_int = int(bi)
                extra_candidates.append((float(prio[b_int]), hi, b_int))

    rem = total_budget - sum(len(s) for s in selected_sets)
    if rem > 0 and extra_candidates:
        extra_candidates.sort(key=lambda t: -t[0])
        for _, hi, bi in extra_candidates:
            if rem <= 0:
                break
            if len(selected_sets[hi]) < max_b and bi not in selected_sets[hi]:
                selected_sets[hi].add(bi)
                rem -= 1

    return [np.asarray(sorted(s), dtype=np.int32) for s in selected_sets]


__all__ = [
    "moment_box_dtype",
    "pack_moment_boxes",
    "score_moment_boxes",
    "accumulate_value_residual",
    "CertifiedEpsResult",
    "certified_eps_exact_attention",
    "allocate_adaptive_head_blocks",
]
