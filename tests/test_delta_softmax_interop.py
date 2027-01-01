"""Unit & integration tests for GitHub Issue #20:
Delta-Softmax Attention (`qwen3_5_delta_softmax`, arXiv:2612.20844) x HorizonKV NVMe L4 interop.

Uses faithful duck-typed mocks of `DeltaSoftmaxQwen35Attention`, `SphericalCapSidecar`,
`DeltaSoftmaxPagedCache`, and a hybrid `ArraysCache` + Delta-Softmax model (matching exact
shapes, gated `q_proj -> (q, gate)`, `q_norm`/`k_norm`, `erase_kernel`, `Survival-Time RoPE`,
and `_cur_in_think_mask`/`_cur_think_end_mask` semantics from `pgg3/mlx-lm@feat/delta-softmax-qwen35`)
with ZERO hard dependency on `pgg3/mlx-lm`.
"""

from __future__ import annotations

import copy
import math
import types
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pytest

pytest.importorskip("mlx", reason="Apple Silicon MLX backend not available on this platform")
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

import horizonkv
from horizonkv.crypto import L4IntegrityError, generate_l4_key
from horizonkv.delta_softmax import (
    HorizonDeltaSoftmaxAttention,
    HorizonDeltaSoftmaxL4Cache,
    close_delta_softmax_cache,
    delta_softmax_cache_stats,
    delta_softmax_page_damage_ops,
    infer_delta_softmax_dims,
    is_delta_softmax_qwen35_attention,
    load_delta_softmax_session,
    make_delta_softmax_horizonkv_cache,
    patch_delta_softmax_with_horizonkv,
    save_delta_softmax_session,
)


# ---------------------------------------------------------------------------
# Faithful duck-typed mocks matching pgg3/mlx-lm@feat/delta-softmax-qwen35
# ---------------------------------------------------------------------------


def _l2_normalize(x: mx.array, eps: float = 1e-6) -> mx.array:
    norm = mx.sqrt(mx.sum(mx.square(x), axis=-1, keepdims=True))
    return x / mx.maximum(norm, eps)


class MockSphericalCapSidecar(nn.Module):
    """Duck-typed mirror of `SphericalCapSidecar` with think-carrier spherical-cap erasure."""

    def __init__(
        self,
        hidden_size: int,
        num_kv_heads: int,
        erase_dim: int = 8,
        min_margin: float = 0.5,
        init_margin: float = 0.65,
        gamma_floor: float = 0.15,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_kv_heads = int(num_kv_heads)
        self.erase_dim = int(erase_dim)
        self.min_margin = float(min_margin)
        self.gamma_floor = float(gamma_floor)

        proj_dim = self.num_kv_heads * self.erase_dim
        self.w_q_erase = nn.Linear(self.hidden_size, proj_dim, bias=False)
        self.w_k_erase = nn.Linear(self.hidden_size, proj_dim, bias=False)
        self.erase_gate = nn.Linear(self.hidden_size, self.num_kv_heads, bias=False)
        self.write_gate = nn.Linear(self.hidden_size, self.num_kv_heads, bias=False)

        self.kappa_val = mx.full((self.num_kv_heads,), float(init_margin), dtype=mx.float32)
        self.erase_bias = mx.full((1, self.num_kv_heads, 1), -4.0, dtype=mx.float32)
        self.write_bias = mx.full((1, self.num_kv_heads, 1), -2.0, dtype=mx.float32)

    def kappa(self) -> mx.array:
        return self.kappa_val

    def __call__(
        self,
        x: mx.array,
        beta_multiplier: float = 1.0,
        in_think_mask: Optional[mx.array] = None,
        think_end_mask: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        B, L, _ = x.shape
        H, DE = self.num_kv_heads, self.erase_dim
        if L == 0:
            z4 = mx.zeros((B, H, 0, DE), dtype=mx.float32)
            z3 = mx.zeros((B, H, 0), dtype=mx.float32)
            return z4, z4, z3, z3, self.kappa()

        xf = x.astype(mx.float32)
        u_raw = self.w_q_erase(xf).reshape(B, L, H, DE).transpose(0, 2, 1, 3)
        w_raw = self.w_k_erase(xf).reshape(B, L, H, DE).transpose(0, 2, 1, 3)

        # Channel 0 is the dedicated `<think>` spherical-cap carrier (matching upstream use_think_carrier=True)
        u_perp = _l2_normalize(u_raw[..., 1:], eps=1e-12)
        w_perp = _l2_normalize(w_raw[..., 1:], eps=1e-12)
        if think_end_mask is not None:
            em = think_end_mask[:, None, :, None].astype(mx.float32)
            u0 = mx.broadcast_to(em, (B, H, L, 1))
            u = mx.concatenate([u0, (1.0 - em) * u_perp], axis=-1)
        else:
            u = mx.concatenate([mx.zeros((B, H, L, 1), dtype=mx.float32), u_perp], axis=-1)

        if in_think_mask is not None:
            tm = in_think_mask[:, None, :, None].astype(mx.float32)
            alpha = 0.95
            w0 = mx.broadcast_to(tm * alpha, (B, H, L, 1))
            w_rest = 1.0 - tm + tm * math.sqrt(max(1.0 - alpha * alpha, 1e-8))
            w_tok = mx.concatenate([w0, w_rest * w_perp], axis=-1)
        else:
            w_tok = mx.concatenate([mx.zeros((B, H, L, 1), dtype=mx.float32), w_perp], axis=-1)

        beta_logit = self.erase_gate(xf).transpose(0, 2, 1) + self.erase_bias
        gamma_logit = self.write_gate(xf).transpose(0, 2, 1) + self.write_bias
        if in_think_mask is not None:
            gamma_logit = gamma_logit + in_think_mask[:, None, :].astype(mx.float32) * 8.0

        beta = nn.softplus(beta_logit) * float(beta_multiplier)
        if think_end_mask is not None:
            em_b = think_end_mask[:, None, :].astype(mx.float32)
            beta = beta * (1.0 - em_b) + em_b * (24.0 * float(beta_multiplier))

        sig = mx.sigmoid(gamma_logit)
        gamma = mx.clip((sig - self.gamma_floor) / (1.0 - self.gamma_floor), 0.0, 1.0)
        return u, w_tok, beta, gamma, self.kappa()


class MockDeltaSoftmaxPagedCache:
    """Exact stock `DeltaSoftmaxPagedCache` mirror (RAM watermark drop, no NVMe L4)."""

    def __init__(
        self,
        block_size: int = 16,
        evict_eps: float = 0.01,
        max_pages: int = 256,
        sink_blocks: int = 4,
        recent_blocks: int = 16,
    ):
        self.block_size = int(block_size)
        self.log_evict_eps = math.log(max(1e-12, float(evict_eps)))
        self.max_pages = int(max_pages)
        self.sink_blocks = int(sink_blocks)
        self.recent_blocks = int(recent_blocks)

        self.offset = 0
        self.page_k: Optional[mx.array] = None
        self.page_v: Optional[mx.array] = None
        self.page_w: Optional[mx.array] = None
        self.page_gamma: Optional[mx.array] = None
        self.page_log_mass: Optional[mx.array] = None
        self.tail_k: Optional[mx.array] = None
        self.tail_v: Optional[mx.array] = None
        self.tail_w: Optional[mx.array] = None
        self.tail_gamma: Optional[mx.array] = None
        self.in_think_state: Optional[mx.array] = None

    @property
    def tail_len(self) -> int:
        return 0 if self.tail_k is None else int(self.tail_k.shape[2])

    @property
    def num_active_pages(self) -> int:
        return 0 if self.page_k is None else int(self.page_k.shape[2])

    def _select_pages(self, keep_indices: list[int]) -> None:
        if self.page_k is None:
            return
        if not keep_indices:
            self.page_k = self.page_v = self.page_w = self.page_gamma = self.page_log_mass = None
            return
        idx = mx.array(keep_indices, dtype=mx.int32)
        self.page_k = mx.take(self.page_k, idx, axis=2)
        self.page_v = mx.take(self.page_v, idx, axis=2)
        self.page_w = mx.take(self.page_w, idx, axis=2)
        self.page_gamma = mx.take(self.page_gamma, idx, axis=2)
        self.page_log_mass = mx.take(self.page_log_mass, idx, axis=2)

    def _enforce_budget(self) -> None:
        if self.page_log_mass is None:
            return
        n_pages = self.num_active_pages
        if n_pages <= self.sink_blocks and (self.max_pages <= 0 or n_pages <= self.max_pages):
            return
        scores = mx.max(self.page_log_mass, axis=(0, 1)).tolist()
        prot_s = min(self.sink_blocks, n_pages)
        keep = [i for i, s in enumerate(scores) if i < prot_s or s >= self.log_evict_eps]
        if len(keep) < n_pages:
            self._select_pages(keep)
            if self.page_log_mass is None:
                return
            scores = [scores[i] for i in keep]
            n_pages = len(scores)
        if self.max_pages > 0 and n_pages > self.max_pages:
            needed_drop = n_pages - self.max_pages
            prot_s = min(self.sink_blocks, n_pages)
            prot_r = min(self.recent_blocks, max(0, n_pages - prot_s))
            cand_range = list(range(prot_s, n_pages - prot_r))
            if len(cand_range) < needed_drop:
                cand_range = list(range(prot_s, n_pages))
            if len(cand_range) < needed_drop:
                cand_range = list(range(n_pages))
            gammas = mx.mean(self.page_gamma, axis=(0, 1)).tolist()
            cand_sorted = sorted(
                cand_range,
                key=lambda idx: (1 if scores[idx] >= -1e-4 else 0, scores[idx], -gammas[idx], idx),
            )
            drop_set = set(cand_sorted[:needed_drop])
            self._select_pages([i for i in range(n_pages) if i not in drop_set])

    def prepare_subblock(self, keys_sub, values_sub, u_sub, beta_sub, kappa):
        B, H, step, D = keys_sub.shape
        blk = self.block_size
        n_act = self.num_active_pages
        t_len = self.tail_len
        lm_end = None
        k_parts, v_parts = [], []
        if n_act > 0:
            if step == 1:
                lm_end = delta_softmax_page_damage_ops(
                    self.page_w, u_sub, self.page_gamma, beta_sub, self.page_log_mass, kappa
                )
                lm_q = lm_end[:, :, None, :]
            else:
                sim = mx.matmul(self.page_w, mx.swapaxes(u_sub, -1, -2))
                kap = kappa.reshape(1, H, 1, 1)
                hinge = mx.square(mx.maximum(sim - kap, 0.0) / mx.maximum(1.0 - kap, 1e-4))
                dmg = self.page_gamma[..., None] * beta_sub[:, :, None, :] * hinge
                lm_traj = self.page_log_mass[..., None] - mx.cumsum(dmg, axis=-1)
                lm_end = lm_traj[..., -1]
                lm_q = lm_traj.transpose(0, 1, 3, 2)
            k_parts.append(self.page_k.reshape(B, H, n_act * blk, D))
            v_parts.append(self.page_v.reshape(B, H, n_act * blk, D))
            hist_bias = mx.repeat(lm_q[..., None], blk, axis=-1).reshape(B, H, step, n_act * blk)
        else:
            hist_bias = None
        if t_len > 0:
            k_parts.append(self.tail_k)
            v_parts.append(self.tail_v)
        k_parts.append(keys_sub)
        v_parts.append(values_sub)
        k_all = mx.concatenate(k_parts, axis=2) if len(k_parts) > 1 else k_parts[0]
        v_all = mx.concatenate(v_parts, axis=2) if len(v_parts) > 1 else v_parts[0]
        tail_bias = mx.zeros((B, H, step, t_len + step), dtype=mx.float32)
        bias_2d = tail_bias if hist_bias is None else mx.concatenate([hist_bias, tail_bias], axis=-1)
        surv_q_off = n_act * blk + t_len
        return k_all, v_all, bias_2d, lm_end, surv_q_off

    def commit_subblock(self, keys_sub, values_sub, w_sub, gamma_sub, lm_end):
        B, H, step, D = keys_sub.shape
        blk = self.block_size
        if lm_end is not None and self.page_log_mass is not None:
            self.page_log_mass = lm_end
        tk = keys_sub if self.tail_k is None else mx.concatenate([self.tail_k, keys_sub], axis=2)
        tv = values_sub if self.tail_v is None else mx.concatenate([self.tail_v, values_sub], axis=2)
        tw = w_sub if self.tail_w is None else mx.concatenate([self.tail_w, w_sub], axis=2)
        tg = gamma_sub if self.tail_gamma is None else mx.concatenate([self.tail_gamma, gamma_sub], axis=2)
        self.offset += step
        if int(tk.shape[2]) == blk:
            pk_new = tk.reshape(B, H, 1, blk, D)
            pv_new = tv.reshape(B, H, 1, blk, D)
            pw_new = _l2_normalize(tw.sum(axis=2, keepdims=True))
            pg_new = tg.mean(axis=2, keepdims=True)
            plm_new = mx.zeros((B, H, 1), dtype=mx.float32)
            if self.page_k is None:
                self.page_k, self.page_v = pk_new, pv_new
                self.page_w, self.page_gamma, self.page_log_mass = pw_new, pg_new, plm_new
            else:
                self.page_k = mx.concatenate([self.page_k, pk_new], axis=2)
                self.page_v = mx.concatenate([self.page_v, pv_new], axis=2)
                self.page_w = mx.concatenate([self.page_w, pw_new], axis=2)
                self.page_gamma = mx.concatenate([self.page_gamma, pg_new], axis=2)
                self.page_log_mass = mx.concatenate([self.page_log_mass, plm_new], axis=2)
            self.tail_k = self.tail_v = self.tail_w = self.tail_gamma = None
            self._enforce_budget()
        else:
            self.tail_k, self.tail_v, self.tail_w, self.tail_gamma = tk, tv, tw, tg


class MockDeltaSoftmaxQwen35Attention(nn.Module):
    """Exact duck-typed mirror of `DeltaSoftmaxQwen35Attention` (gated q_proj, QK-norm, partial RoPE, Survival-Time RoPE)."""

    def __init__(
        self,
        hidden_size: int = 64,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        head_dim: int = 32,
        partial_rotary_factor: float = 0.25,
    ):
        super().__init__()
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.scale = float(self.head_dim ** -0.5)
        self.beta_multiplier: float = 1.0
        self._cur_in_think_mask: Optional[mx.array] = None
        self._cur_think_end_mask: Optional[mx.array] = None

        self.q_proj = nn.Linear(hidden_size, 2 * self.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_attention_heads * self.head_dim, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        rope_dim = max(2, int(round(self.head_dim * partial_rotary_factor)))
        self.rope = nn.RoPE(rope_dim, traditional=False, base=1000000.0)
        self.erase_kernel = MockSphericalCapSidecar(
            hidden_size=hidden_size,
            num_kv_heads=self.num_key_value_heads,
            erase_dim=8,
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[MockDeltaSoftmaxPagedCache] = None,
    ) -> mx.array:
        B, L, _ = x.shape
        if L == 0:
            return mx.zeros_like(x)
        q_proj_output = self.q_proj(x)
        queries, gate = mx.split(
            q_proj_output.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)
        keys_raw, values_raw = self.k_proj(x), self.v_proj(x)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys_unrot = self.k_norm(
            keys_raw.reshape(B, L, self.num_key_value_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = values_raw.reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)

        u, w_tok, beta, gamma, kappa = self.erase_kernel(
            x,
            beta_multiplier=self.beta_multiplier,
            in_think_mask=self._cur_in_think_mask,
            think_end_mask=self._cur_think_end_mask,
        )
        n_rep = self.num_attention_heads // self.num_key_value_heads
        assert cache is not None
        blk = cache.block_size
        out_chunks = []
        s = 0
        while s < L:
            step = min(L - s, blk - cache.tail_len)
            q_sub = queries[:, :, s : s + step, :]
            k_sub = keys_unrot[:, :, s : s + step, :]
            v_sub = values[:, :, s : s + step, :]
            u_sub = u[:, :, s : s + step, :]
            w_sub = w_tok[:, :, s : s + step, :]
            b_sub = beta[:, :, s : s + step]
            g_sub = gamma[:, :, s : s + step]

            k_all_unrot, v_all, bias_2d, lm_end, surv_q_off = cache.prepare_subblock(
                k_sub, v_sub, u_sub, b_sub, kappa
            )
            q_rot = self.rope(q_sub, offset=surv_q_off)
            k_rot = self.rope(k_all_unrot, offset=0)
            k_len = int(k_rot.shape[2])
            q_pos = mx.arange(surv_q_off, surv_q_off + step)[:, None]
            k_pos = mx.arange(k_len)[None, :]
            causal_ok = q_pos >= k_pos
            bias_q = mx.repeat(bias_2d, n_rep, axis=1) if n_rep > 1 else bias_2d
            attn_mask = mx.where(causal_ok[None, None, :, :], bias_q, -1e9).astype(q_rot.dtype)
            out_sub = mx.fast.scaled_dot_product_attention(
                q_rot, k_rot, v_all, scale=self.scale, mask=attn_mask
            )
            out_chunks.append(out_sub)
            cache.commit_subblock(k_sub, v_sub, w_sub, g_sub, lm_end)
            s += step
        output = out_chunks[0] if len(out_chunks) == 1 else mx.concatenate(out_chunks, axis=2)
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output * mx.sigmoid(gate))


class MockHybridLinearLayer(nn.Module):
    """Minimal recurrent linear layer exercising `ArraysCache` alongside Delta-Softmax."""

    is_linear = True

    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def __call__(self, x: mx.array, cache=None) -> mx.array:
        B, L, D = x.shape
        y = self.proj(x)
        if cache is not None:
            prev = cache.cache[0] if cache.cache[0] is not None else mx.zeros((B, 1, D), dtype=x.dtype)
            running = prev + mx.mean(y, axis=1, keepdims=True) * 0.1
            cache.cache[0] = running
            cache.cache[1] = mx.array([L], dtype=mx.int32)
            return x + y + running
        return x + y


class MockDeltaSoftmaxLayer(nn.Module):
    is_linear = False

    def __init__(self, hidden_size: int = 64, n_heads: int = 4, n_kv: int = 2, head_dim: int = 32):
        super().__init__()
        self.self_attn = MockDeltaSoftmaxQwen35Attention(
            hidden_size=hidden_size,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
        )

    def __call__(self, x: mx.array, cache=None) -> mx.array:
        return x + self.self_attn(x, cache=cache)


class MockHybridDeltaSoftmaxModel(nn.Module):
    """2-layer hybrid model (Layer 0: Linear ArraysCache, Layer 1: Delta-Softmax Attention)."""

    THINK_START_ID = 10
    THINK_END_ID = 11

    def __init__(self, vocab_size: int = 128, hidden_size: int = 64):
        super().__init__()
        self.args = types.SimpleNamespace(
            dsoft=types.SimpleNamespace(
                block_size=16,
                evict_eps=0.01,
                max_pages_per_layer=6,
                sink_blocks=2,
                recent_blocks=2,
                think_start_token_id=self.THINK_START_ID,
                think_end_token_id=self.THINK_END_ID,
                think_erase_token_id=self.THINK_END_ID,
            )
        )
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = [
            MockHybridLinearLayer(hidden_size),
            MockDeltaSoftmaxLayer(hidden_size, n_heads=4, n_kv=2, head_dim=32),
        ]
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def _compute_think_masks(self, inputs: mx.array, caches: list) -> tuple[mx.array, mx.array]:
        B, L = inputs.shape
        ds_caches = [c for c in caches if hasattr(c, "in_think_state")]
        prev = (
            ds_caches[0].in_think_state
            if (ds_caches and ds_caches[0].in_think_state is not None)
            else mx.zeros((B, 1), dtype=mx.bool_)
        )
        is_start = inputs == self.THINK_START_ID
        is_end = inputs == self.THINK_END_ID
        if L == 1:
            in_think = mx.where(is_start, True, mx.where(is_end, False, prev))
            next_state = in_think
        else:
            idx = mx.arange(1, L + 1, dtype=mx.int32).reshape(1, L)
            last_set = mx.cummax(mx.where(is_start, idx, -2), axis=-1)
            init_set = mx.where(prev, 0, -2)
            eff_set = mx.maximum(last_set, init_set)
            last_reset = mx.cummax(mx.where(is_end, idx, -1), axis=-1)
            in_think = eff_set > last_reset
            next_state = in_think[:, -1:]
        for c in ds_caches:
            c.in_think_state = next_state
        return in_think, is_end

    def __call__(self, inputs: mx.array, cache: list) -> mx.array:
        in_think, think_end = self._compute_think_masks(inputs, cache)
        fa_attns = [l.self_attn for l in self.layers if not l.is_linear]
        for a in fa_attns:
            a._cur_in_think_mask = in_think
            a._cur_think_end_mask = think_end
        try:
            h = self.embed_tokens(inputs)
            for layer, c in zip(self.layers, cache):
                h = layer(h, cache=c)
            return self.lm_head(h)
        finally:
            for a in fa_attns:
                a._cur_in_think_mask = None
                a._cur_think_end_mask = None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_detection_accepts_delta_softmax_and_rejects_others():
    mx.random.seed(1)
    ds_attn = MockDeltaSoftmaxQwen35Attention(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=32)
    assert is_delta_softmax_qwen35_attention(ds_attn) is True
    assert infer_delta_softmax_dims(ds_attn) == (4, 2, 32)

    wrapped = HorizonDeltaSoftmaxAttention(ds_attn)
    assert is_delta_softmax_qwen35_attention(wrapped) is True
    assert infer_delta_softmax_dims(wrapped) == (4, 2, 32)

    # Verify zero weight copy (references exact same projection & erase_kernel objects)
    assert wrapped._orig is ds_attn
    assert wrapped._orig.q_proj.weight is ds_attn.q_proj.weight
    assert wrapped._orig.erase_kernel is ds_attn.erase_kernel

    # Standard GQA (no erase_kernel, non-gated q_proj) -> rejected
    class _StdGQA(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_heads = 4
            self.n_kv_heads = 2
            self.head_dim = 32
            self.q_proj = nn.Linear(64, 4 * 32, bias=False)
            self.k_proj = nn.Linear(64, 2 * 32, bias=False)
            self.v_proj = nn.Linear(64, 2 * 32, bias=False)
            self.o_proj = nn.Linear(4 * 32, 64, bias=False)
            self.rope = nn.RoPE(8)

    assert is_delta_softmax_qwen35_attention(_StdGQA()) is False

    # Gated Qwen3.5 GQA WITHOUT erase_kernel -> rejected
    class _GatedNoErase(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_attention_heads = 4
            self.num_key_value_heads = 2
            self.head_dim = 32
            self.q_proj = nn.Linear(64, 2 * 4 * 32, bias=False)
            self.k_proj = nn.Linear(64, 2 * 32, bias=False)
            self.v_proj = nn.Linear(64, 2 * 32, bias=False)
            self.o_proj = nn.Linear(4 * 32, 64, bias=False)
            self.rope = nn.RoPE(8)

    assert is_delta_softmax_qwen35_attention(_GatedNoErase()) is False

    # Wrong q_proj shape (non-gated) WITH erase_kernel -> rejected
    bad_shape = _StdGQA()
    bad_shape.erase_kernel = ds_attn.erase_kernel
    assert is_delta_softmax_qwen35_attention(bad_shape) is False

    # Qwen4-like with indexer -> rejected
    ds_with_idx = MockDeltaSoftmaxQwen35Attention()
    ds_with_idx.indexer = object()
    assert is_delta_softmax_qwen35_attention(ds_with_idx) is False


def test_bit_exact_zero_diff_parity_when_no_cold_pages(tmp_path: Path):
    """When n_cold_pages == 0, HorizonDeltaSoftmaxAttention + L4Cache is 0.000000 bit-identical to stock."""
    mx.random.seed(42)
    attn_stock = MockDeltaSoftmaxQwen35Attention(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=32
    )
    mx.eval(attn_stock.parameters())
    attn_hkv = HorizonDeltaSoftmaxAttention(attn_stock)

    c_stock = MockDeltaSoftmaxPagedCache(block_size=16, evict_eps=0.01, max_pages=32, sink_blocks=2, recent_blocks=4)
    c_hkv = HorizonDeltaSoftmaxL4Cache(
        block_size=16,
        evict_eps=0.01,
        max_pages=32,
        sink_blocks=2,
        recent_blocks=4,
        n_kv_heads=2,
        head_dim=32,
        nvme_dir=tmp_path / "l4_parity",
        layer_idx=0,
    )
    try:
        # Phase 1: Prefill 54 tokens (3 full pages + 6 tail tokens), including a <think> block that gets erased!
        x_pre = mx.random.normal((1, 54, 64)).astype(mx.float32)
        in_think = mx.zeros((1, 54), dtype=mx.bool_)
        in_think_np = np.zeros((1, 54), dtype=np.bool_)
        in_think_np[0, 32:48] = True  # Page 2 is a <think> draft page
        think_end_np = np.zeros((1, 54), dtype=np.bool_)
        think_end_np[0, 48] = True  # Token 48 closes </think> and erases Page 2!
        in_think = mx.array(in_think_np)
        think_end = mx.array(think_end_np)

        attn_stock._cur_in_think_mask = in_think
        attn_stock._cur_think_end_mask = think_end
        y_stock = attn_stock(x_pre, cache=c_stock)

        # Setting masks on wrapper proxies cleanly to _orig!
        attn_hkv._cur_in_think_mask = in_think
        attn_hkv._cur_think_end_mask = think_end
        y_hkv = attn_hkv(x_pre, cache=c_hkv)
        mx.eval(y_stock, y_hkv)

        diff_pre = float(mx.max(mx.abs(y_stock - y_hkv)).item())
        assert diff_pre == 0.0, f"Prefill parity must be 0.000000, got {diff_pre}"

        # Phase 2: 24 autoregressive decode steps (crossing another page boundary so Stage-1 GC fires!)
        attn_stock._cur_in_think_mask = None
        attn_stock._cur_think_end_mask = None
        attn_hkv._cur_in_think_mask = None
        attn_hkv._cur_think_end_mask = None

        for step in range(24):
            xt = mx.random.normal((1, 1, 64)).astype(mx.float32)
            ys = attn_stock(xt, cache=c_stock)
            yh = attn_hkv(xt, cache=c_hkv)
            mx.eval(ys, yh)
            diff = float(mx.max(mx.abs(ys - yh)).item())
            assert diff == 0.0, f"Decode step {step} parity must be 0.000000, got {diff}"

        assert c_hkv.n_cold_pages == 0
        assert c_hkv.spilled_pages_l4 == 0
        assert c_hkv.disk_bytes() == 0
        assert c_hkv.erased_pages_gc >= 1
        assert c_hkv.num_active_pages == c_stock.num_active_pages
        assert c_hkv.offset == c_stock.offset == 78
    finally:
        c_hkv.close()


def test_stage1_erased_think_pages_gc_zero_nvme_bytes(tmp_path: Path):
    """Erased `<think>` draft pages (log_mass < log_evict_eps) are physically GC'd in RAM with disk_bytes() == 0."""
    mx.random.seed(7)
    attn_stock = MockDeltaSoftmaxQwen35Attention(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=32
    )
    mx.eval(attn_stock.parameters())
    attn_hkv = HorizonDeltaSoftmaxAttention(attn_stock)

    # Budget holds sinks (2) + recent (2) + buffer = 8 pages; we emit 12 <think> draft pages and erase them all!
    nvme_dir = tmp_path / "stage1_only"
    cache = HorizonDeltaSoftmaxL4Cache(
        block_size=16,
        evict_eps=0.01,
        max_pages=8,
        sink_blocks=2,
        recent_blocks=2,
        n_kv_heads=2,
        head_dim=32,
        nvme_dir=nvme_dir,
        layer_idx=0,
    )
    try:
        # 1. 2 sink pages (32 tokens, outside <think>)
        x_sink = mx.random.normal((1, 32, 64)).astype(mx.float32)
        mx.eval(attn_hkv(x_sink, cache=cache))
        assert cache.num_active_pages == 2

        # 2. Repeatedly write 3-page <think> drafts (48 tokens) followed by 16-token answer starting with </think>
        for cycle in range(4):
            x_draft = mx.random.normal((1, 48, 64)).astype(mx.float32)
            attn_hkv._cur_in_think_mask = mx.ones((1, 48), dtype=mx.bool_)
            attn_hkv._cur_think_end_mask = mx.zeros((1, 48), dtype=mx.bool_)
            mx.eval(attn_hkv(x_draft, cache=cache))

            # Close </think> on token 0 of a 16-token non-think page so draft pages are erased and GC'd on close!
            x_close = mx.random.normal((1, 16, 64)).astype(mx.float32)
            end_m = np.zeros((1, 16), dtype=np.bool_)
            end_m[0, 0] = True
            attn_hkv._cur_in_think_mask = mx.zeros((1, 16), dtype=mx.bool_)
            attn_hkv._cur_think_end_mask = mx.array(end_m)
            mx.eval(attn_hkv(x_close, cache=cache))

        attn_hkv._cur_in_think_mask = None
        attn_hkv._cur_think_end_mask = None

        # All 12 <think> draft pages (4 * 3) MUST be physically GC'd in RAM with 0 B written to NVMe!
        assert cache.erased_pages_gc == 12, f"Expected 12 erased pages GC'd, got {cache.erased_pages_gc}"
        assert cache.erased_tokens_gc == 12 * 16
        assert cache.spilled_pages_l4 == 0
        assert cache.spilled_tokens_l4 == 0
        assert cache.n_cold_pages == 0
        assert cache.disk_bytes() == 0
        assert not nvme_dir.exists() or len(list(nvme_dir.glob("*.blk"))) == 0
        # 2 sinks + 4 non-think answer pages = 6 active pages <= max_pages=8
        assert cache.num_active_pages == 6
    finally:
        cache.close()


def test_stage2_persistent_overflow_nvme_spill_and_buried_fact_recall(tmp_path: Path):
    """Persistent surviving pages overflowing max_pages spill to NVMe L4 and recall a buried fact via Survival-Time RoPE."""
    mx.random.seed(99)
    H_q, H_kv, D, hidden = 4, 2, 32, 32

    # Construct an exact identity-routed Delta-Softmax layer so unrotated Q/K/V content recall is analytically crisp!
    attn = MockDeltaSoftmaxQwen35Attention(
        hidden_size=hidden,
        num_attention_heads=H_q,
        num_key_value_heads=H_kv,
        head_dim=D,
        partial_rotary_factor=0.25,  # RoPE rotates dims [0:8]; dims [8:32] carry pure content!
    )
    eye = mx.eye(D, dtype=mx.float32)
    # q_proj outputs [q_h0, gate_h0, q_h1, gate_h1, ...] where q=x, gate=+10 (sigmoid ~ 1.0)
    q_blocks = []
    for _ in range(H_q):
        q_blocks.append(eye)
        q_blocks.append(mx.zeros_like(eye))
    attn.q_proj.weight = mx.concatenate(q_blocks, axis=0)
    attn.k_proj.weight = mx.concatenate([eye] * H_kv, axis=0)
    attn.v_proj.weight = mx.concatenate([eye] * H_kv, axis=0)
    attn.o_proj.weight = mx.concatenate([eye / float(H_q)] * H_q, axis=1)
    # Zero out erasure beta and equalize write_gate so all persistent pages have identical gamma (deterministic FIFO spill!)
    attn.beta_multiplier = 0.0
    attn.erase_kernel.write_gate.weight = mx.zeros_like(attn.erase_kernel.write_gate.weight)
    mx.eval(attn.parameters())

    attn_hkv = HorizonDeltaSoftmaxAttention(attn)

    c_stock = MockDeltaSoftmaxPagedCache(block_size=16, evict_eps=0.01, max_pages=6, sink_blocks=2, recent_blocks=2)
    c_hkv = HorizonDeltaSoftmaxL4Cache(
        block_size=16,
        evict_eps=0.01,
        max_pages=6,
        sink_blocks=2,
        recent_blocks=2,
        n_kv_heads=H_kv,
        head_dim=D,
        nvme_dir=tmp_path / "l4_recall",
        layer_idx=0,
        top_cold_pages=4,
        box_top_blocks=16,
    )
    try:
        # Distinct content signature in RoPE-invariant dims [16:24] for the buried persistent fact!
        needle_vec = np.zeros((D,), dtype=np.float32)
        needle_vec[16] = 6.0
        needle_vec[17] = -6.0
        needle_vec[18] = 6.0
        needle_vec[19] = 6.0

        # Distractor vectors live strictly in dims [8:16] (orthogonal to needle_vec in dims [16:24]!)
        rng = np.random.default_rng(1234)
        def _make_distractor(n_toks: int) -> mx.array:
            arr = np.zeros((1, n_toks, D), dtype=np.float32)
            arr[0, :, 8:16] = rng.normal(0.0, 1.0, size=(n_toks, 8)).astype(np.float32)
            return mx.array(arr)

        # Pages 0..1: sink pages (32 tokens)
        x_sinks = _make_distractor(32)
        mx.eval(attn(x_sinks, cache=c_stock), attn_hkv(x_sinks, cache=c_hkv))

        # Page 2 (tokens 32..47): contains our buried persistent needle at token 37!
        x_page2 = np.array(_make_distractor(16))
        x_page2[0, 5, :] = needle_vec
        x_page2_mx = mx.array(x_page2)
        mx.eval(attn(x_page2_mx, cache=c_stock), attn_hkv(x_page2_mx, cache=c_hkv))

        # Pages 3..18 (16 more persistent pages = 256 tokens): heavily overflow max_pages=6!
        # Stock permanently watermark-drops Page 2; HorizonKV spills Page 2 + other persistent pages to NVMe L4!
        for _ in range(16):
            xd = _make_distractor(16)
            mx.eval(attn(xd, cache=c_stock), attn_hkv(xd, cache=c_hkv))

        assert c_hkv.erased_pages_gc == 0
        assert c_hkv.spilled_pages_l4 == 13  # 19 total pages - 6 active = 13 spilled persistent pages!
        assert c_hkv.spilled_tokens_l4 == 13 * 16
        assert c_hkv.n_cold_pages == 13
        assert c_hkv.disk_bytes() > 0
        assert c_hkv.num_active_pages == 6  # Active GPU VRAM strictly bounded at max_pages=6!
        # Compact cold metadata: fp16 log_mass (2*H_kv) + birth_id (4) + fp16 erasure w (2*H_kv*DE) + gamma (2*H_kv) + alive (1)
        assert c_hkv._cold_page_log_mass is not None
        assert c_hkv._cold_page_log_mass.dtype == np.float16
        assert c_hkv._cold_page_log_mass.shape[1] == H_kv
        de = int(c_hkv._cold_erase_dim)
        assert c_hkv.host_bytes() == 13 * (H_kv * 2 + 4 + H_kv * de * 2 + H_kv * 2 + 1)

        # Query aligned with buried persistent needle_vec!
        q_arr = np.zeros((1, 1, D), dtype=np.float32)
        q_arr[0, 0, :] = needle_vec
        x_query = mx.array(q_arr)

        y_stock = attn(x_query, cache=c_stock)
        y_hkv = attn_hkv(x_query, cache=c_hkv)
        mx.eval(y_stock, y_hkv)

        # Measure energy along the needle direction (dims 16:20):
        # Stock dropped Page 2 -> can only see self (diluted or zero before self-weight), wait:
        # Even stronger check: send a query matching needle_vec's key in dims [16:20] while v_needle has a UNIQUE value in dims [24:28]!
        # First check needle alignment already proves cold L4 read happened:
        io_stats = c_hkv.l4_io_stats()
        assert io_stats["l4_read_bytes"] > 0
        assert io_stats["l4_blocks_read"] > 0

        # Now prove exact VALUE recall of a distinct payload in dims [24:28] (absent from x_query itself!)
        v_mat = np.eye(D, dtype=np.float32)
        # Diagonal map dims [20:24] -> dims [24:28] in V so a query with energy ONLY in [20:24] gets directional payload!
        v_mat[24:28, 20:24] = 8.0 * np.eye(4, dtype=np.float32)
        v_mat[24:28, 24:28] = 0.0
        attn.v_proj.weight = mx.concatenate([mx.array(v_mat)] * H_kv, axis=0)
        mx.eval(attn.v_proj.weight)

        # Use a clean second cache pair for payload verification
        c_stock2 = MockDeltaSoftmaxPagedCache(block_size=16, evict_eps=0.01, max_pages=5, sink_blocks=1, recent_blocks=1)
        c_hkv2 = HorizonDeltaSoftmaxL4Cache(
            block_size=16,
            evict_eps=0.01,
            max_pages=5,
            sink_blocks=1,
            recent_blocks=1,
            n_kv_heads=H_kv,
            head_dim=D,
            nvme_dir=tmp_path / "l4_payload",
            layer_idx=0,
            top_cold_pages=2,
            box_top_blocks=16,
        )
        try:
            # Sink page 0
            mx.eval(attn(_make_distractor(16), cache=c_stock2), attn_hkv(_make_distractor(16), cache=c_hkv2))
            # Page 1: buried fact token has key=[20:24] AND value payload=[24:28] (scaled 8x via v_mat!)
            fact_page = np.array(_make_distractor(16))
            fact_key = np.zeros((D,), dtype=np.float32)
            fact_key[20:24] = [5.0, -5.0, 5.0, 5.0]
            fact_page[0, 3, :] = fact_key
            mx.eval(attn(mx.array(fact_page), cache=c_stock2), attn_hkv(mx.array(fact_page), cache=c_hkv2))

            # Spill Page 1 with 12 distractor pages (dims [8:16] only)
            for _ in range(12):
                xd = _make_distractor(16)
                mx.eval(attn(xd, cache=c_stock2), attn_hkv(xd, cache=c_hkv2))

            # Confirm Page 1 was truly evicted out of active GPU RAM and spilled to NVMe L4!
            assert 1 not in c_hkv2._active_page_ids
            assert c_hkv2._cold_page_birth_ids is not None
            assert 1 in c_hkv2._cold_page_birth_ids[: c_hkv2.n_cold_pages].tolist()

            # Now set v_proj payload map to 0 for the query step itself (so ONLY the archived page's V has payload [24:28]!)
            v_zero_payload = np.eye(D, dtype=np.float32)
            v_zero_payload[24:28, :] = 0.0
            attn.v_proj.weight = mx.concatenate([mx.array(v_zero_payload)] * H_kv, axis=0)
            mx.eval(attn.v_proj.weight)

            q_probe = mx.array(fact_key.reshape(1, 1, D))
            out_stock = attn(q_probe, cache=c_stock2)
            out_hkv = attn_hkv(q_probe, cache=c_hkv2)
            mx.eval(out_stock, out_hkv)

            payload_stock = np.array(out_stock[0, 0, 24:28], dtype=np.float32)
            payload_hkv = np.array(out_hkv[0, 0, 24:28], dtype=np.float32)
            expected_dir = np.array([1.0, -1.0, 1.0, 1.0], dtype=np.float32)

            # Stock dropped Page 1 -> ZERO payload energy in dims [24:28]!
            assert float(np.linalg.norm(payload_stock)) < 1e-4, f"Stock should have lost Page 1, got {payload_stock}"
            # HorizonKV recalled Page 1 from NVMe L4 -> strong payload aligned with buried fact!
            hkv_norm = float(np.linalg.norm(payload_hkv))
            hkv_cos = float(np.dot(payload_hkv, expected_dir) / (hkv_norm * np.linalg.norm(expected_dir) + 1e-9))
            assert hkv_norm > 5.0, f"HorizonKV failed to recall buried payload from NVMe L4: {payload_hkv}"
            assert hkv_cos > 0.99, f"Recalled payload direction mismatch: cos={hkv_cos:.4f}, vec={payload_hkv}"
        finally:
            c_hkv2.close()
    finally:
        c_hkv.close()


@pytest.mark.parametrize("encrypt", [False, True])
@pytest.mark.parametrize("sector_align", [False, True])
def test_hybrid_delta_softmax_session_save_load_roundtrip(
    tmp_path: Path, encrypt: bool, sector_align: bool
):
    """Atomic save/load roundtrip (plaintext + AES-256-GCM + sector_align + hybrid ArraysCache) matches live logits."""
    from mlx_lm.models.cache import ArraysCache

    mx.random.seed(2026)
    key = generate_l4_key() if encrypt else None
    model = MockHybridDeltaSoftmaxModel(vocab_size=128, hidden_size=64)
    mx.eval(model.parameters())

    n_patched = patch_delta_softmax_with_horizonkv(model)
    assert n_patched == 1
    assert isinstance(model.layers[1].self_attn, HorizonDeltaSoftmaxAttention)

    caches_live = make_delta_softmax_horizonkv_cache(
        model,
        nvme_dir=tmp_path / "live_nvme",
        block_size=16,
        evict_eps=0.01,
        max_pages=6,
        sink_blocks=2,
        recent_blocks=2,
        top_cold_pages=4,
        sector_align=sector_align,
        encrypt_l4=encrypt,
        encryption_key=key,
    )
    caches_loaded = None
    try:
        assert isinstance(caches_live[0], ArraysCache)
        assert isinstance(caches_live[1], HorizonDeltaSoftmaxL4Cache)

        # Build a sequence with:
        #   - 32 sink tokens
        #   - 32 <think> draft tokens + </think> (triggers Stage-1 RAM GC!)
        #   - 160 persistent tokens + 7 tail tokens (triggers Stage-2 NVMe L4 spill + non-empty tail!)
        #   - ends inside <think> so in_think_state == True is also persisted losslessly!
        rng = np.random.default_rng(77)
        toks_sink = rng.integers(20, 120, size=(32,), dtype=np.int32)
        toks_think = np.concatenate([
            np.array([model.THINK_START_ID], dtype=np.int32),
            rng.integers(20, 120, size=(31,), dtype=np.int32),
            np.array([model.THINK_END_ID], dtype=np.int32),
        ])
        toks_persist = rng.integers(20, 120, size=(166,), dtype=np.int32)
        toks_persist[-1] = model.THINK_START_ID  # leave in_think_state == True!
        seq = np.concatenate([toks_sink, toks_think, toks_persist])[None, :]

        # Prefill in two chunks
        for s0 in range(0, seq.shape[1], 64):
            lg = model(mx.array(seq[:, s0 : s0 + 64]), cache=caches_live)
            mx.eval(lg)

        ds_live: HorizonDeltaSoftmaxL4Cache = caches_live[1]
        assert ds_live.erased_pages_gc > 0
        assert ds_live.spilled_pages_l4 > 0
        assert ds_live.n_cold_pages > 0
        assert ds_live.tail_len > 0
        assert ds_live.disk_bytes() > 0
        assert ds_live.in_think_state is not None
        assert ds_live.in_think_state.dtype == mx.bool_
        assert bool(ds_live.in_think_state[0, 0].item()) is True

        # Verify 4 KiB sector alignment on live .blk files
        if sector_align:
            for arch in ds_live._l4_archives:
                assert arch._disk_blk_bytes % 4096 == 0
                assert arch._blk_file is not None and arch._blk_file.stat().st_size % 4096 == 0

        # Verify telemetry works with both dedicated stats helper AND universal horizonkv.cache_stats!
        ds_stats = delta_softmax_cache_stats(caches_live)
        assert ds_stats["n_delta_softmax_layers"] == 1
        assert ds_stats["erased_pages_gc"] == ds_live.erased_pages_gc
        assert ds_stats["spilled_pages_l4"] == ds_live.spilled_pages_l4
        assert ds_stats["l4_nvme_bytes"] == ds_live.disk_bytes()

        univ_stats = horizonkv.cache_stats(caches_live)
        assert univ_stats["n_horizon_layers"] == 1
        assert univ_stats["l4_nvme_bytes"] == ds_live.disk_bytes()
        assert univ_stats["gpu_kv_bytes"] == ds_live.gpu_kv_bytes()

        # Save session atomically
        sdir = tmp_path / "saved_dsoft_sess"
        save_delta_softmax_session(caches_live, sdir, encryption_key=key)

        if sector_align:
            for blk_p in sdir.glob("*.blk"):
                assert blk_p.stat().st_size % 4096 == 0

        # Security / anti-downgrade checks
        if encrypt:
            with pytest.raises(L4IntegrityError):
                load_delta_softmax_session(sdir)
            with pytest.raises(L4IntegrityError):
                load_delta_softmax_session(sdir, encryption_key=b"X" * 32)
        else:
            with pytest.raises(L4IntegrityError):
                load_delta_softmax_session(sdir, require_encryption=True)

        # Load session and verify exact state restoration
        caches_loaded = load_delta_softmax_session(sdir, encryption_key=key)
        assert len(caches_loaded) == 2
        assert isinstance(caches_loaded[0], ArraysCache)
        assert isinstance(caches_loaded[1], HorizonDeltaSoftmaxL4Cache)
        ds_loaded: HorizonDeltaSoftmaxL4Cache = caches_loaded[1]
        assert ds_loaded.offset == ds_live.offset
        assert ds_loaded.erased_pages_gc == ds_live.erased_pages_gc
        assert ds_loaded.spilled_pages_l4 == ds_live.spilled_pages_l4
        assert ds_loaded.n_cold_pages == ds_live.n_cold_pages
        assert ds_loaded.in_think_state is not None and ds_loaded.in_think_state.dtype == mx.bool_
        assert bool(ds_loaded.in_think_state[0, 0].item()) is True

        # Next-token logits across 12 decode steps (including cold L4 retrieval!) MUST match live EXACTLY!
        for step in range(12):
            nxt = mx.array([[int(rng.integers(20, 120))]], dtype=mx.int32)
            lg_live = model(nxt, cache=caches_live)
            lg_res = model(nxt, cache=caches_loaded)
            mx.eval(lg_live, lg_res)
            diff = float(mx.max(mx.abs(lg_live - lg_res)).item())
            assert diff == 0.0, f"Loaded session logit mismatch at step {step} (enc={encrypt}, align={sector_align}): {diff}"

        # Pushing more persistent pages into resumed reader writes to private delta files WITHOUT mutating checkpoint!
        base_blk_sizes = {p.name: p.stat().st_size for p in sdir.glob("*.blk")}
        extra = mx.array(rng.integers(20, 120, size=(1, 48), dtype=np.int32))
        mx.eval(model(extra, cache=caches_loaded))
        for p in sdir.glob("*.blk"):
            assert p.stat().st_size == base_blk_sizes[p.name], "Saved checkpoint mutated by resumed reader!"
        assert any(a._delta_blk_fd >= 0 for a in ds_loaded._l4_archives)

        # Replacement save into the SAME session_dir stages into gen_<id>/ atomically
        save_delta_softmax_session(caches_loaded, sdir, encryption_key=key)
        gen_dirs = [p for p in sdir.iterdir() if p.is_dir() and p.name.startswith("gen_")]
        assert len(gen_dirs) == 1

        # Verify __deepcopy__ creates an independent fork
        ac_fork = copy.deepcopy(caches_live[0])
        forked = copy.deepcopy(ds_live)
        try:
            assert forked.offset == ds_live.offset
            assert forked.n_cold_pages == ds_live.n_cold_pages
            nxt = mx.array([[42]], dtype=mx.int32)
            lg_a = model(nxt, cache=caches_live)
            lg_b = model(nxt, cache=[ac_fork, forked])
            mx.eval(lg_a, lg_b)
            assert float(mx.max(mx.abs(lg_a - lg_b)).item()) == 0.0
        finally:
            forked.close()
        # Closing fork MUST NOT break live cache
        mx.eval(model(mx.array([[43]], dtype=mx.int32), cache=caches_live))
    finally:
        close_delta_softmax_cache(caches_live)
        if caches_loaded is not None:
            close_delta_softmax_cache(caches_loaded)


def test_delta_softmax_ram_mode_spill_chronological_and_log_mass_bias(tmp_path: Path):
    """RAM-only mode (`nvme_dir=None`) spills to Host RAM, preserves chronological birth order + cold log_mass bias, and saves to disk."""
    mx.random.seed(314)
    H_q, H_kv, D = 4, 2, 32
    cache = HorizonDeltaSoftmaxL4Cache(
        block_size=16,
        evict_eps=0.01,
        max_pages=3,
        sink_blocks=1,
        recent_blocks=1,
        n_kv_heads=H_kv,
        head_dim=D,
        nvme_dir=None,  # RAM mode
        top_cold_pages=4,
    )
    try:
        # Manually push 6 full pages (16 tokens each) with distinct partial log_mass on page 2 (-1.5) vs page 1 (0.0)
        kappa = mx.full((H_kv,), 0.8, dtype=mx.float32)
        for p in range(6):
            k_sub = mx.random.normal((1, H_kv, 16, D)).astype(mx.float32)
            v_sub = mx.random.normal((1, H_kv, 16, D)).astype(mx.float32)
            u_sub = mx.zeros((1, H_kv, 16, 8), dtype=mx.float32)
            w_sub = mx.zeros((1, H_kv, 16, 8), dtype=mx.float32)
            b_sub = mx.zeros((1, H_kv, 16), dtype=mx.float32)
            g_sub = mx.full((1, H_kv, 16), 0.2, dtype=mx.float32)
            _, _, _, lm_end, _ = cache.prepare_subblock(k_sub, v_sub, u_sub, b_sub, kappa)
            if p == 2 and lm_end is not None and lm_end.shape[2] >= 2:
                # Impart exact partial damage -1.5 to active page index 1 (not below log_evict_eps=-4.605)
                lm_np = np.array(lm_end, dtype=np.float32)
                lm_np[0, :, 1] = -1.5
                lm_end = mx.array(lm_np, dtype=mx.float32)
            cache.commit_subblock(k_sub, v_sub, w_sub, g_sub, lm_end)

        assert cache.spilled_pages_l4 == 3
        assert cache.n_cold_pages == 3
        assert cache.disk_bytes() == 0
        assert cache.host_bytes() > 0

        q_unrot = mx.random.normal((1, H_q, 1, D)).astype(mx.float32)
        cold_k, cold_v, cold_lm = cache.retrieve_cold_for_query(q_unrot, top_pages=3)
        mx.eval(cold_k, cold_v, cold_lm)
        assert cold_k.shape == (1, H_kv, 3 * 16, D)
        assert cold_v.shape == (1, H_kv, 3 * 16, D)
        assert cold_lm.shape == (1, H_kv, 3)
        # Verify the -1.5 partial damage survived int8/fp16 spill accurately!
        lm_vals = np.array(cold_lm[0], dtype=np.float32)
        assert np.any(np.isclose(lm_vals, -1.5, atol=1e-2)), f"Expected -1.5 cold log_mass, got {lm_vals}"

        # Export RAM-mode cache cleanly to disk & verify cold reload
        sdir = tmp_path / "ram_to_disk_sess"
        save_delta_softmax_session([cache], sdir)
        loaded = load_delta_softmax_session(sdir)
        try:
            assert len(loaded) == 1
            assert loaded[0].n_cold_pages == 3
            assert loaded[0].disk_bytes() > 0
            ck2, cv2, clm2 = loaded[0].retrieve_cold_for_query(q_unrot, top_pages=3)
            mx.eval(ck2, cv2, clm2)
            assert float(mx.max(mx.abs(cold_k - ck2)).item()) == 0.0
            assert float(mx.max(mx.abs(cold_v - cv2)).item()) == 0.0
            assert float(mx.max(mx.abs(cold_lm - clm2)).item()) == 0.0
        finally:
            close_delta_softmax_cache(loaded)
    finally:
        cache.close()


def test_delta_softmax_ephemeral_refusal_and_ciphertext_tamper_detection(tmp_path: Path):
    """Ephemeral encrypted cache refuses save without persistent key; 1-bit tamper on saved .blk raises L4IntegrityError."""
    mx.random.seed(55)
    H_q, H_kv, D = 4, 2, 32
    eph_cache = HorizonDeltaSoftmaxL4Cache(
        block_size=16,
        evict_eps=0.01,
        max_pages=2,
        sink_blocks=1,
        recent_blocks=0,
        n_kv_heads=H_kv,
        head_dim=D,
        nvme_dir=tmp_path / "eph_l4",
        encrypt_l4=True,  # ephemeral key (no encryption_key supplied!)
    )
    loaded = None
    try:
        kappa = mx.full((H_kv,), 0.8, dtype=mx.float32)
        for _ in range(5):
            k_sub = mx.random.normal((1, H_kv, 16, D)).astype(mx.float32)
            v_sub = mx.random.normal((1, H_kv, 16, D)).astype(mx.float32)
            u_sub = mx.zeros((1, H_kv, 16, 8), dtype=mx.float32)
            w_sub = mx.zeros((1, H_kv, 16, 8), dtype=mx.float32)
            b_sub = mx.zeros((1, H_kv, 16), dtype=mx.float32)
            g_sub = mx.full((1, H_kv, 16), 0.1, dtype=mx.float32)
            _, _, _, lm_end, _ = eph_cache.prepare_subblock(k_sub, v_sub, u_sub, b_sub, kappa)
            eph_cache.commit_subblock(k_sub, v_sub, w_sub, g_sub, lm_end)

        assert eph_cache.n_cold_pages == 3
        sdir = tmp_path / "enc_tamper_sess"
        # Ephemeral-key session MUST refuse persistence without explicit persistent key
        with pytest.raises(ValueError, match="ephemeral"):
            save_delta_softmax_session([eph_cache], sdir)

        # Persisting with an explicit key succeeds
        key = generate_l4_key()
        save_delta_softmax_session([eph_cache], sdir, encryption_key=key)

        # Flip 1 bit inside one saved encrypted .blk file -> MUST fail closed with L4IntegrityError on cold read!
        blk_files = sorted(sdir.glob("*.blk"))
        assert len(blk_files) == H_kv
        raw = bytearray(blk_files[0].read_bytes())
        raw[len(raw) // 2] ^= 0x01
        blk_files[0].write_bytes(bytes(raw))

        loaded = load_delta_softmax_session(sdir, encryption_key=key)
        q_unrot = mx.random.normal((1, H_q, 1, D)).astype(mx.float32)
        with pytest.raises(L4IntegrityError):
            loaded[0].retrieve_cold_for_query(q_unrot, top_pages=3)
    finally:
        eph_cache.close()
        if loaded is not None:
            close_delta_softmax_cache(loaded)


@pytest.mark.parametrize("encrypt", [False, True])
def test_qwen4_exact_nvme_io_counters_sync_async_and_parallel(tmp_path: Path, encrypt: bool):
    """Verify HorizonQwen4LayerCache exact NVMe I/O byte counters across sync, QD=16 parallel, delta, and async prefetch."""
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache, qwen4_cache_stats

    mx.random.seed(19)
    key = generate_l4_key() if encrypt else None
    c = HorizonQwen4LayerCache(
        n_kv_heads=2,
        head_dim=32,
        idx_dim=16,
        compress_ratio=4,
        disk_path=tmp_path / "L00",
        hot_window=16,
        refresh_interval=4,
        dtype=mx.float32,
        async_prefetch=True,
        encrypt_l4=encrypt,
        encryption_key=key,
    )
    snap = None
    try:
        # 1. Append 136 blocks -> 2 full Super-Boxes (128 blocks) + 8 tail blocks
        nb = 136
        k_b = mx.random.normal((1, 2, nb * 4, 32)).astype(mx.float32)
        v_b = mx.random.normal((1, 2, nb * 4, 32)).astype(mx.float32)
        idx_b = mx.random.normal((1, nb, 16)).astype(mx.float32)
        c.append_blocks(k_b, v_b, idx_b)

        st_w = c.l4_io_stats()
        if encrypt:
            exp_w = nb * c._disk_kv_bytes + 2 * c._disk_idx_page_bytes + 2 * c._disk_sbox_bytes
        else:
            exp_w = nb * (c._disk_kv_bytes + c._disk_idx_bytes) + 2 * c._disk_sbox_bytes
        assert st_w["l4_write_bytes"] == exp_w
        assert st_w["l4_write_ops"] >= 3

        # 2. Disjoint multi-run reads (> 4 runs) exercising QD=16 parallel worker return accounting!
        disjoint_kv = np.array([0, 20, 40, 60, 80, 100, 120], dtype=np.int32)  # 7 runs > 4 -> _NVME_POOL!
        c.read_kv_blocks_raw(disjoint_kv)
        c.read_sbox_range(0, 2)
        c.read_idx_sboxes(np.array([0, 1], dtype=np.int32))
        st_r = c.l4_io_stats()
        assert st_r["l4_kv_read_bytes"] == 7 * c._disk_kv_bytes
        assert st_r["l4_sbox_read_bytes"] == 2 * c._disk_sbox_bytes
        if encrypt:
            assert st_r["l4_idx_read_bytes"] == 2 * c._disk_idx_page_bytes
        else:
            assert st_r["l4_idx_read_bytes"] == 128 * c._disk_idx_bytes
        assert st_r["l4_read_bytes"] == (
            st_r["l4_kv_read_bytes"] + st_r["l4_idx_read_bytes"] + st_r["l4_sbox_read_bytes"]
        )
        assert st_r["l4_read_ops"] >= 9

        # 3. Reset & verify background _prefetch_decode_blocks_cpu does NOT mutate self until harvested
        c.reset_io_stats()
        assert c.l4_io_stats()["l4_read_bytes"] == 0
        assert c.l4_io_stats()["l4_write_bytes"] == 0
        q_i_np = np.ones((2, 16), dtype=np.float32)
        _, _, _, _, _, pf_io = c._prefetch_decode_blocks_cpu(
            q_i_np, nb * 4 - 1, c.n_blocks, c.n_sboxes, c._sbox_tail[: c._sbox_tail_n].copy(), 4, 8, 0.25
        )
        assert c.l4_io_stats()["l4_read_bytes"] == 0
        c._absorb_prefetch_io(pf_io)
        agg = qwen4_cache_stats([c])
        assert agg["l4_read_bytes"] == c.l4_io_stats()["l4_read_bytes"] > 0
        assert agg["l4_kv_read_bytes"] > 0
        assert agg["l4_idx_read_bytes"] > 0

        # 4. Snapshot resets I/O stats & counts delta writes + base/delta reads cleanly
        snap = c.snapshot()
        assert snap.l4_io_stats()["l4_read_bytes"] == 0
        assert snap.l4_io_stats()["l4_write_bytes"] == 0
        k_d = mx.random.normal((1, 2, 16, 32)).astype(mx.float32)
        v_d = mx.random.normal((1, 2, 16, 32)).astype(mx.float32)
        idx_d = mx.random.normal((1, 4, 16)).astype(mx.float32)
        snap.append_blocks(k_d, v_d, idx_d)
        snap.read_kv_blocks_raw(np.array([0, nb, nb + 1], dtype=np.int32))
        st_snap = snap.l4_io_stats()
        assert st_snap["l4_write_bytes"] == 4 * (snap._delta_disk_kv_bytes + snap._delta_disk_idx_bytes)
        assert st_snap["l4_kv_read_bytes"] == snap._disk_kv_bytes + 2 * snap._delta_disk_kv_bytes
    finally:
        if snap is not None:
            snap.close()
        c.close()


def test_attach_save_load_cache_stats_delta_softmax_universal(tmp_path: Path) -> None:
    """Universal `horizonkv.attach()` auto-detects `delta_softmax` BEFORE GQA and wires make_cache/save/load/stats."""
    mx.random.seed(99)
    model = MockHybridDeltaSoftmaxModel(vocab_size=128, hidden_size=64)
    model.args = types.SimpleNamespace(
        dsoft=types.SimpleNamespace(block_size=16, evict_eps=0.01, max_pages_per_layer=6, sink_blocks=2, recent_blocks=2)
    )
    mx.eval(model.parameters())

    assert horizonkv.detect_architecture(model) == "delta_softmax"
    horizonkv.attach(model, nvme_dir=tmp_path / "attach_ds", sector_align=True)
    assert model._horizonkv_info["family"] == "delta_softmax"
    assert model._horizonkv_info["patched_layers"] == 1
    assert isinstance(model.layers[1].self_attn, HorizonDeltaSoftmaxAttention)

    caches = model.make_cache()
    reopened = None
    try:
        rng = np.random.default_rng(123)
        seq = np.concatenate([
            rng.integers(20, 120, size=(32,), dtype=np.int32),
            np.array([model.THINK_START_ID], dtype=np.int32),
            rng.integers(20, 120, size=(31,), dtype=np.int32),
            np.array([model.THINK_END_ID], dtype=np.int32),
            rng.integers(20, 120, size=(160,), dtype=np.int32),
        ])[None, :]
        for s0 in range(0, seq.shape[1], 64):
            mx.eval(model(mx.array(seq[:, s0 : s0 + 64]), cache=caches))

        st = horizonkv.cache_stats(caches)
        assert st["erased_pages_gc"] > 0
        assert st["spilled_pages_l4"] > 0
        assert st["l4_nvme_bytes"] > 0

        sdir = tmp_path / "universal_ds_sess"
        horizonkv.save_session(caches, sdir)
        reopened = horizonkv.load_session(sdir)
        nxt = mx.array([[42]], dtype=mx.int32)
        lg_live = model(nxt, cache=caches)
        lg_open = model(nxt, cache=reopened)
        mx.eval(lg_live, lg_open)
        assert float(mx.max(mx.abs(lg_live - lg_open)).item()) == 0.0
    finally:
        if reopened is not None:
            horizonkv.close_cache(reopened)
        horizonkv.close_cache(caches)


def test_delta_softmax_attach_max_pages_and_refresh_interval(tmp_path: Path) -> None:
    """Issue #20 follow-up (@pgg3): `horizonkv.attach()` forwards `max_pages` and `refresh_interval`,
    caching cold L4 decode retrievals across `refresh_interval` steps and reducing disk reads."""
    mx.random.seed(2026)
    model = MockHybridDeltaSoftmaxModel(vocab_size=128, hidden_size=64)
    # Give model a huge default max_pages_per_layer=512 so attach(max_pages=6) proves explicit override works!
    model.args = types.SimpleNamespace(
        dsoft=types.SimpleNamespace(block_size=16, evict_eps=0.01, max_pages_per_layer=512, sink_blocks=2, recent_blocks=2)
    )
    mx.eval(model.parameters())

    horizonkv.attach(model, nvme_dir=tmp_path / "ds_ri", max_pages=6, refresh_interval=4, sector_align=True)
    assert model._horizonkv_info["max_pages"] == 6
    assert model._horizonkv_info["refresh_interval"] == 4

    caches = model.make_cache()
    reopened = None
    try:
        ds: HorizonDeltaSoftmaxL4Cache = caches[1]
        assert ds.max_pages == 6
        assert ds.refresh_interval == 4

        rng = np.random.default_rng(321)
        seq = rng.integers(20, 120, size=(1, 256), dtype=np.int32)
        for s0 in range(0, 256, 64):
            mx.eval(model(mx.array(seq[:, s0 : s0 + 64]), cache=caches))
        assert ds.spilled_pages_l4 > 0 and ds.n_cold_pages > 0

        # Step 1 after prefill refreshes cold working set; steps 2, 3, 4 MUST reuse cache (0 new disk reads)!
        mx.eval(model(mx.array([[25]], dtype=mx.int32), cache=caches))
        io_after_1 = ds.l4_io_stats()["l4_blocks_read"]
        for tok in (26, 27, 28):
            mx.eval(model(mx.array([[tok]], dtype=mx.int32), cache=caches))
        io_after_4 = ds.l4_io_stats()["l4_blocks_read"]
        assert io_after_4 == io_after_1, (
            f"Expected 0 extra L4 reads during cached decode steps 2..4, got {io_after_1} -> {io_after_4}"
        )

        # Step 5 hits refresh_interval=4 boundary and triggers a fresh L4 read
        mx.eval(model(mx.array([[29]], dtype=mx.int32), cache=caches))
        io_after_5 = ds.l4_io_stats()["l4_blocks_read"]
        assert io_after_5 > io_after_4, "Expected fresh L4 read on step 5 (refresh_interval=4 boundary)"

        # Verify refresh_interval persists through save_session / load_session
        sdir = tmp_path / "ds_ri_sess"
        horizonkv.save_session(caches, sdir)
        reopened = horizonkv.load_session(sdir)
        assert reopened[1].refresh_interval == 4
        assert reopened[1].max_pages == 6
    finally:
        if reopened is not None:
            horizonkv.close_cache(reopened)
        horizonkv.close_cache(caches)



