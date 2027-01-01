"""Matched-memory KV eviction baselines in MLX for fair head-to-head comparison.

Implements BOTH:
  1. Strictly O(1)-memory streaming baselines (apples-to-apples peak memory):
     - StreamingLLM (sink + local window)
     - H2O (sink + local window + observed-attention heavy-hitters)
     - Streaming-SnapKV (chunked O(1) SnapKV with obs-window + 1D pooling, uniform K)
     - Streaming-PyramidKV (chunked O(1) PyramidKV with linearly decreasing layer K)
  2. Offline O(T)-prefill baselines (explicitly flagged as O(T) peak memory!):
     - Offline-SnapKV (full O(T) prefill attention, then compress using trailing obs window)
     - Offline-PyramidKV (full O(T) prefill attention, pyramid layer allocation)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def pyramid_layer_allocation(n_layers: int, total_k: int, ratio_top_to_bot: float = 0.25) -> list[int]:
    """Classic PyramidKV linear decrease from bottom layer L00 to top layer L_{N-1}."""
    weights = [1.0 - (1.0 - ratio_top_to_bot) * (l / max(1, n_layers - 1)) for l in range(n_layers)]
    s = sum(weights)
    ks = [max(4, int(round(total_k * w / s))) for w in weights]
    # Exact budget match
    while sum(ks) > total_k:
        idx = int(np.argmax(ks))
        ks[idx] -= 1
    while sum(ks) < total_k:
        idx = int(np.argmin(ks))
        ks[idx] += 1
    return ks


def _box_pool_1d(x: mx.array, kernel: int = 7) -> mx.array:
    """1D average pooling along last axis (SnapKV / PyramidKV cluster pooling). x: (G, L)."""
    if kernel <= 1 or x.shape[-1] == 0:
        return x
    pad_l = kernel // 2
    pad_r = kernel - 1 - pad_l
    xp = mx.pad(x, [(0, 0), (pad_l, pad_r)])
    L = x.shape[-1]
    acc = mx.zeros_like(x)
    for o in range(kernel):
        acc = acc + xp[:, o : o + L]
    return acc / float(kernel)


@dataclass
class BaselineConfig:
    method: Literal["streamingllm", "h2o", "streaming_snapkv", "streaming_pyramidkv", "offline_snapkv", "offline_pyramidkv"]
    w_per_layer: list[int]
    k_per_layer: list[int]
    sink: int = 4
    obs_window: int = 32
    pool_kernel: int = 7
    h2o_decay: float = 0.98
    state_dtype: mx.Dtype = mx.bfloat16
    l2_bits: int = 16  # 16 (bf16) or 8 (exact per-token symmetric int8 for apples-to-apples budget matching)


def _q8(x: mx.array) -> tuple[mx.array, mx.array]:
    amax = mx.maximum(mx.max(mx.abs(x), axis=-1, keepdims=True), 1e-6)
    sc = (amax / 127.0).astype(mx.float16)
    return mx.clip(mx.round(x / sc.astype(mx.float32)), -127.0, 127.0).astype(mx.int8), sc


def _dq8(q: mx.array, sc: mx.array) -> mx.array:
    return q.astype(mx.float32) * sc.astype(mx.float32)


class StreamingKVBaselineState:
    """Strictly O(1)-memory KV eviction state for StreamingLLM / H2O / Streaming-SnapKV / Streaming-PyramidKV."""

    def __init__(self, n_q: int, n_kv: int, d_h: int, W: int, K: int, cfg: BaselineConfig):
        self.n_q = n_q
        self.n_kv = n_kv
        self.n_rep = n_q // n_kv
        self.d_h = d_h
        self.W = int(W)
        self.K = int(K)
        self.SINK = int(cfg.sink)
        self.cfg = cfg
        self.sdtype = cfg.state_dtype
        self.l2_int8 = (cfg.l2_bits == 8)

        self.sink_k = mx.zeros((n_kv, self.SINK, d_h), dtype=self.sdtype)
        self.sink_v = mx.zeros((n_kv, self.SINK, d_h), dtype=self.sdtype)
        self.n_sink = 0

        self.ring_k = mx.zeros((n_kv, 0, d_h), dtype=self.sdtype)
        self.ring_v = mx.zeros((n_kv, 0, d_h), dtype=self.sdtype)
        self.ring_pos = mx.zeros((0,), dtype=mx.int32)
        self.ring_sc = mx.zeros((n_kv, 0), dtype=mx.float32)

        st_dt = mx.int8 if self.l2_int8 else self.sdtype
        self.st_k = mx.zeros((n_kv, self.K, d_h), dtype=st_dt)
        self.st_v = mx.zeros((n_kv, self.K, d_h), dtype=st_dt)
        self.st_ks = mx.ones((n_kv, self.K, 1), dtype=mx.float16) if self.l2_int8 else None
        self.st_vs = mx.ones((n_kv, self.K, 1), dtype=mx.float16) if self.l2_int8 else None
        self.st_pos = mx.full((n_kv, self.K), -1, dtype=mx.int32)
        self.st_sc = mx.full((n_kv, self.K), -1e30, dtype=mx.float32)
        self.t = 0

    def state_bytes(self) -> int:
        el = self.sdtype.size
        total = 2 * self.n_kv * (self.SINK + self.W) * self.d_h * el
        if self.l2_int8:
            total += self.n_kv * self.K * (2 * self.d_h * 1 + 4)
        else:
            total += 2 * self.n_kv * self.K * self.d_h * el
        total += self.n_kv * self.K * 8 + self.W * (4 + self.n_kv * 4)
        return int(total)

    def forward_chunk(self, q_rot: mx.array, k_rot: mx.array, v: mx.array) -> mx.array:
        H, C, d = q_rot.shape
        G, N_REP = self.n_kv, self.n_rep
        t0 = self.t
        q_pos = t0 + mx.arange(C, dtype=mx.int32)
        ring_start = mx.maximum(q_pos - self.W + 1, 0)

        n_sk = self.n_sink
        n_st = self.K
        n_rg = self.ring_k.shape[1]

        if C == 1 or self.K == 0:
            dedupe_cut = ring_start
        else:
            dedupe_cut = mx.full((C,), max(0, t0 - n_rg), dtype=mx.int32)
        k_parts, v_parts, m_parts = [], [], []
        if n_sk > 0:
            k_parts.append(self.sink_k[:, :n_sk, :].astype(mx.float32))
            v_parts.append(self.sink_v[:, :n_sk, :].astype(mx.float32))
            sk_pos = mx.arange(n_sk, dtype=mx.int32)[None, None, :]
            m_parts.append(mx.broadcast_to(sk_pos < dedupe_cut[None, :, None], (G, C, n_sk)))
        if n_st > 0:
            if self.l2_int8:
                k_parts.append(_dq8(self.st_k, self.st_ks))
                v_parts.append(_dq8(self.st_v, self.st_vs))
            else:
                k_parts.append(self.st_k.astype(mx.float32))
                v_parts.append(self.st_v.astype(mx.float32))
            m_parts.append((self.st_pos[:, None, :] >= self.SINK) & (self.st_pos[:, None, :] < dedupe_cut[None, :, None]))
        if n_rg > 0:
            k_parts.append(self.ring_k.astype(mx.float32))
            v_parts.append(self.ring_v.astype(mx.float32))
            if C == 1 or self.K == 0:
                dist_rg = q_pos[None, :, None] - self.ring_pos[None, None, :]
                m_parts.append(mx.broadcast_to((dist_rg >= 0) & (dist_rg < self.W), (G, C, n_rg)))
            else:
                m_parts.append(mx.ones((G, C, n_rg), dtype=mx.bool_))
        k_parts.append(k_rot)
        v_parts.append(v)
        dist_ch = q_pos[None, :, None] - q_pos[None, None, :]
        # For StreamingLLM (K==0), preserve exact sliding window W (plus sinks in chunk 0);
        # for eviction baselines (K>0), allow full intra-chunk causal attention before L1->L2 promotion.
        if self.K == 0:
            m_ch = (dist_ch >= 0) & ((dist_ch < self.W) | (q_pos[None, None, :] < self.SINK))
        else:
            m_ch = dist_ch >= 0
        m_parts.append(mx.broadcast_to(m_ch, (G, C, C)))

        K_all = mx.concatenate(k_parts, axis=1)
        V_all = mx.concatenate(v_parts, axis=1)
        valid = mx.concatenate(m_parts, axis=2)

        qg = q_rot.reshape(G, N_REP, C, d)
        logits = mx.matmul(qg, K_all[:, None].transpose(0, 1, 3, 2)) * (d ** -0.5)
        logits = mx.where(valid[:, None, :, :], logits, -1e9)
        A = mx.softmax(logits, axis=-1)
        out = mx.matmul(A, V_all[:, None]).reshape(H, C, d)

        # Update sinks
        if t0 < self.SINK:
            take = min(self.SINK - t0, C)
            if t0 == 0 and take == self.SINK:
                self.sink_k = k_rot[:, :self.SINK, :].astype(self.sdtype)
                self.sink_v = v[:, :self.SINK, :].astype(self.sdtype)
            else:
                sk_l = [self.sink_k[:, :t0, :], k_rot[:, :take, :].astype(self.sdtype)]
                sv_l = [self.sink_v[:, :t0, :], v[:, :take, :].astype(self.sdtype)]
                rem = self.SINK - (t0 + take)
                if rem > 0:
                    sk_l.append(self.sink_k[:, t0 + take:, :])
                    sv_l.append(self.sink_v[:, t0 + take:, :])
                self.sink_k = mx.concatenate(sk_l, axis=1)
                self.sink_v = mx.concatenate(sv_l, axis=1)
            self.n_sink = min(self.SINK, t0 + take)

        # Compute importance scores according to method
        comb_k = mx.concatenate([self.ring_k, k_rot.astype(self.sdtype)], axis=1) if n_rg > 0 else k_rot.astype(self.sdtype)
        comb_v = mx.concatenate([self.ring_v, v.astype(self.sdtype)], axis=1) if n_rg > 0 else v.astype(self.sdtype)
        comb_pos = mx.concatenate([self.ring_pos, q_pos], axis=0) if n_rg > 0 else q_pos

        if self.K > 0:
            method = self.cfg.method
            if method == "h2o":
                a_grp = mx.mean(A, axis=1)  # (G, C, P)
                a_sum = mx.sum(a_grp, axis=1)  # (G, P)
                decay = self.cfg.h2o_decay ** (C / 128.0)
                live = self.st_pos >= self.SINK
                self.st_sc = mx.where(live, self.st_sc * decay + a_sum[:, n_sk : n_sk + n_st], -1e30)
                off = n_sk + n_st
                rg_sc = (self.ring_sc * decay + a_sum[:, off : off + n_rg]) if n_rg > 0 else mx.zeros((G, 0), dtype=mx.float32)
                ch_sc = a_sum[:, off + n_rg : off + n_rg + C]
                comb_sc = mx.concatenate([rg_sc, ch_sc], axis=1) if n_rg > 0 else ch_sc
            else:
                # Streaming-SnapKV / Streaming-PyramidKV:
                # Use observation window (last obs_window queries in chunk) + 1D box pooling!
                obs = min(self.cfg.obs_window, C)
                A_obs = A[:, :, -obs:, :]  # (G, N_REP, obs, P)
                imp = mx.mean(A_obs, axis=(1, 2))  # (G, P)
                st_imp = imp[:, n_sk : n_sk + n_st]
                off = n_sk + n_st
                loc_imp = imp[:, off : off + n_rg + C]
                loc_pool = _box_pool_1d(loc_imp, self.cfg.pool_kernel)
                live = self.st_pos >= self.SINK
                # Replace/blend store scores from current observation window (SnapKV semantics)
                self.st_sc = mx.where(live, 0.5 * self.st_sc + st_imp, -1e30)
                comb_sc = loc_pool
        else:
            comb_sc = mx.zeros((G, comb_pos.shape[0]), dtype=mx.float32)

        n_comb = comb_pos.shape[0]
        if n_comb > self.W:
            n_exit = n_comb - self.W
            if self.K > 0:
                if self.l2_int8:
                    ex_k, ex_ks = _q8(comb_k[:, :n_exit, :].astype(mx.float32))
                    ex_v, ex_vs = _q8(comb_v[:, :n_exit, :].astype(mx.float32))
                else:
                    ex_k = comb_k[:, :n_exit, :]
                    ex_v = comb_v[:, :n_exit, :]
                ex_pos = comb_pos[:n_exit]
                ex_valid = ex_pos >= self.SINK
                ex_pos_g = mx.broadcast_to(ex_pos[None, :], (G, n_exit))
                ex_sc = mx.where(ex_valid[None, :], comb_sc[:, :n_exit], -1e30)
                cand_k = mx.concatenate([self.st_k, ex_k], axis=1)
                cand_v = mx.concatenate([self.st_v, ex_v], axis=1)
                cand_pos = mx.concatenate([self.st_pos, ex_pos_g], axis=1)
                cand_sc = mx.concatenate([self.st_sc, ex_sc], axis=1)
                order = mx.argpartition(-cand_sc, self.K, axis=1)[:, :self.K]
                self.st_k = mx.take_along_axis(cand_k, order[:, :, None], axis=1)
                self.st_v = mx.take_along_axis(cand_v, order[:, :, None], axis=1)
                self.st_pos = mx.take_along_axis(cand_pos, order, axis=1)
                self.st_sc = mx.take_along_axis(cand_sc, order, axis=1)
                if self.l2_int8:
                    self.st_ks = mx.take_along_axis(mx.concatenate([self.st_ks, ex_ks], axis=1), order[:, :, None], axis=1)
                    self.st_vs = mx.take_along_axis(mx.concatenate([self.st_vs, ex_vs], axis=1), order[:, :, None], axis=1)
            self.ring_k = comb_k[:, n_exit:, :]
            self.ring_v = comb_v[:, n_exit:, :]
            self.ring_pos = comb_pos[n_exit:]
            self.ring_sc = comb_sc[:, n_exit:]
        else:
            self.ring_k = comb_k
            self.ring_v = comb_v
            self.ring_pos = comb_pos
            self.ring_sc = comb_sc

        self.t = t0 + C
        return out


class StreamingBaselineMLXModel:
    """Runs any strict-O(1) streaming KV baseline on any MLX Qwen2 model."""

    def __init__(self, mlx_model: Any, cfg: BaselineConfig, compute_dtype: mx.Dtype = mx.bfloat16):
        self.model = mlx_model
        self.cfg = cfg
        self.compute_dtype = compute_dtype
        self.n_layers = len(mlx_model.model.layers)
        attn0 = mlx_model.model.layers[0].self_attn
        self.n_q = attn0.n_heads
        self.n_kv = attn0.n_kv_heads
        self.d_h = int(getattr(attn0, "head_dim", mlx_model.args.hidden_size // self.n_q))
        self.tie_word_embeddings = bool(getattr(mlx_model.args, "tie_word_embeddings", False))

    def init_states(self) -> list[StreamingKVBaselineState]:
        return [
            StreamingKVBaselineState(
                self.n_q, self.n_kv, self.d_h,
                self.cfg.w_per_layer[li], self.cfg.k_per_layer[li], self.cfg
            )
            for li in range(self.n_layers)
        ]

    def total_state_bytes(self, states: list[StreamingKVBaselineState]) -> int:
        return sum(s.state_bytes() for s in states)

    def _lm_head(self, h_norm: mx.array) -> mx.array:
        h_c = h_norm.astype(self.compute_dtype)
        if self.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(h_c)
        return self.model.lm_head(h_c)

    def forward_chunk(
        self,
        token_ids: mx.array,
        states: list[StreamingKVBaselineState],
        return_logits: bool = True,
        logits_from: int = 0,
    ) -> Optional[mx.array]:
        m = self.model.model
        _, C = token_ids.shape
        offset = states[0].t
        h = m.embed_tokens(token_ids).astype(mx.float32)
        for li, layer in enumerate(m.layers):
            attn = layer.self_attn
            x = mx.fast.rms_norm(h, layer.input_layernorm.weight.astype(mx.float32), layer.input_layernorm.eps).astype(self.compute_dtype)
            q_raw = attn.q_proj(x).astype(mx.float32).reshape(1, C, self.n_q, self.d_h).transpose(0, 2, 1, 3)
            k_raw = attn.k_proj(x).astype(mx.float32).reshape(1, C, self.n_kv, self.d_h).transpose(0, 2, 1, 3)
            v = attn.v_proj(x).astype(mx.float32).reshape(1, C, self.n_kv, self.d_h).transpose(0, 2, 1, 3)
            q_rot = attn.rope(q_raw, offset=offset)
            k_rot = attn.rope(k_raw, offset=offset)
            o = states[li].forward_chunk(q_rot[0], k_rot[0], v[0])
            o_flat = o.transpose(1, 0, 2).reshape(1, C, -1).astype(self.compute_dtype)
            h = h + attn.o_proj(o_flat).astype(mx.float32)
            xn = mx.fast.rms_norm(h, layer.post_attention_layernorm.weight.astype(mx.float32), layer.post_attention_layernorm.eps).astype(self.compute_dtype)
            mid = (nn.silu(layer.mlp.gate_proj(xn).astype(mx.float32)) * layer.mlp.up_proj(xn).astype(mx.float32)).astype(self.compute_dtype)
            h = h + layer.mlp.down_proj(mid).astype(mx.float32)
        if not return_logits:
            return None
        h_n = mx.fast.rms_norm(h[:, logits_from:, :], m.norm.weight.astype(mx.float32), m.norm.eps)
        return self._lm_head(h_n).astype(mx.float32)

    def prefill_and_eval_tail(
        self,
        token_ids: mx.array,
        eval_start: int,
        chunk_size: int = 256,
        states: Optional[list[StreamingKVBaselineState]] = None,
    ) -> tuple[mx.array, list[StreamingKVBaselineState]]:
        if states is None:
            states = self.init_states()
        T = token_ids.shape[1]
        out_chunks = []
        for c0 in range(0, T, chunk_size):
            c1 = min(c0 + chunk_size, T)
            need = c1 > eval_start
            l_from = max(0, eval_start - c0)
            out = self.forward_chunk(token_ids[:, c0:c1], states, return_logits=need, logits_from=l_from)
            ev = []
            for s in states:
                ev.extend([s.sink_k, s.sink_v, s.ring_k, s.ring_v, s.ring_pos, s.ring_sc, s.st_k, s.st_v, s.st_pos, s.st_sc])
                if s.l2_int8:
                    ev.extend([s.st_ks, s.st_vs])
            if out is not None:
                ev.append(out)
                out_chunks.append(out)
            mx.eval(*ev)
        return mx.concatenate(out_chunks, axis=1), states

    def eval_decode_tail(
        self,
        token_ids: mx.array,
        eval_start: int,
        prefill_chunk: int = 512,
        states: Optional[list[StreamingKVBaselineState]] = None,
    ) -> tuple[mx.array, list[StreamingKVBaselineState]]:
        """Strict autoregressive eval: prefill [0:eval_start] in O(1) chunks, then decode [eval_start:T] at chunk=1."""
        if states is None:
            states = self.init_states()
        if eval_start > 0:
            for c0 in range(0, eval_start, prefill_chunk):
                c1 = min(c0 + prefill_chunk, eval_start)
                self.forward_chunk(token_ids[:, c0:c1], states, return_logits=False)
                ev = []
                for s in states:
                    ev.extend([s.sink_k, s.sink_v, s.ring_k, s.ring_v, s.ring_pos, s.ring_sc, s.st_k, s.st_v, s.st_pos, s.st_sc])
                    if s.l2_int8:
                        ev.extend([s.st_ks, s.st_vs])
                mx.eval(*ev)
        T = token_ids.shape[1]
        lgs = []
        for p in range(eval_start, T):
            lg = self.forward_chunk(token_ids[:, p : p + 1], states, return_logits=True, logits_from=0)
            mx.eval(lg)
            lgs.append(lg[0, 0])
        return mx.stack(lgs, axis=0)[None], states

    def generate(
        self,
        prompt_ids: mx.array,
        max_new_tokens: int = 32,
        chunk_size: int = 256,
        stop_token_ids: Optional[set[int]] = None,
    ) -> tuple[list[int], list[StreamingKVBaselineState]]:
        T = prompt_ids.shape[1]
        logits, states = self.prefill_and_eval_tail(prompt_ids, eval_start=T - 1, chunk_size=chunk_size)
        nxt = int(mx.argmax(logits[0, -1]).item())
        out = [nxt]
        if stop_token_ids and nxt in stop_token_ids:
            return out, states
        for _ in range(max_new_tokens - 1):
            logits = self.forward_chunk(mx.array([[nxt]], dtype=mx.int32), states, return_logits=True, logits_from=0)
            mx.eval(logits)
            nxt = int(mx.argmax(logits[0, -1]).item())
            out.append(nxt)
            if stop_token_ids and nxt in stop_token_ids:
                break
        return out, states


class OfflineSnapPyramidMLXModel:
    """Faithful Offline SnapKV / PyramidKV (full O(T) prefill KV -> compress using last obs_window -> decode).

    NOTE: Peak prefill memory is O(T) because full prefill attention is materialized before eviction.
    Included specifically to test both single-turn (where offline peeks at the trailing query) and
    multi-turn (where Turn 2's query arrives AFTER Turn 1's compression).
    """

    def __init__(self, mlx_model: Any, k_per_layer: list[int], W: int = 64, sink: int = 4,
                 obs_window: int = 32, pool_kernel: int = 7, state_dtype: mx.Dtype = mx.bfloat16,
                 compute_dtype: mx.Dtype = mx.bfloat16):
        self.model = mlx_model
        self.k_per_layer = k_per_layer
        self.W = W
        self.sink = sink
        self.obs_window = obs_window
        self.pool_kernel = pool_kernel
        self.sdtype = state_dtype
        self.compute_dtype = compute_dtype
        self.n_layers = len(mlx_model.model.layers)
        attn0 = mlx_model.model.layers[0].self_attn
        self.n_q = attn0.n_heads
        self.n_kv = attn0.n_kv_heads
        self.n_rep = self.n_q // self.n_kv
        self.d_h = int(getattr(attn0, "head_dim", mlx_model.args.hidden_size // self.n_q))
        self.tie_word_embeddings = bool(getattr(mlx_model.args, "tie_word_embeddings", False))

    def _lm_head(self, h_norm: mx.array) -> mx.array:
        h_c = h_norm.astype(self.compute_dtype)
        if self.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(h_c)
        return self.model.lm_head(h_c)

    def prefill_and_compress(self, prompt_ids: mx.array) -> tuple[mx.array, list[dict]]:
        """Run full O(T) prefill, compress KV per layer via SnapKV/PyramidKV, return last-token logits + cache."""
        m = self.model.model
        _, T = prompt_ids.shape
        h = m.embed_tokens(prompt_ids).astype(mx.float32)
        obs = min(self.obs_window, T)
        caches = []
        for li, layer in enumerate(m.layers):
            attn = layer.self_attn
            x = mx.fast.rms_norm(h, layer.input_layernorm.weight.astype(mx.float32), layer.input_layernorm.eps).astype(self.compute_dtype)
            q_raw = attn.q_proj(x).astype(mx.float32).reshape(1, T, self.n_q, self.d_h).transpose(0, 2, 1, 3)
            k_raw = attn.k_proj(x).astype(mx.float32).reshape(1, T, self.n_kv, self.d_h).transpose(0, 2, 1, 3)
            v = attn.v_proj(x).astype(mx.float32).reshape(1, T, self.n_kv, self.d_h).transpose(0, 2, 1, 3)
            q_rot = attn.rope(q_raw)
            k_rot = attn.rope(k_raw)
            # Full exact O(T) attention via Metal SDPA
            o = mx.fast.scaled_dot_product_attention(q_rot, k_rot, v, scale=attn.scale, mask="causal")
            o_flat = o.transpose(0, 2, 1, 3).reshape(1, T, -1).astype(self.compute_dtype)
            h = h + attn.o_proj(o_flat).astype(mx.float32)
            xn = mx.fast.rms_norm(h, layer.post_attention_layernorm.weight.astype(mx.float32), layer.post_attention_layernorm.eps).astype(self.compute_dtype)
            mid = (nn.silu(layer.mlp.gate_proj(xn).astype(mx.float32)) * layer.mlp.up_proj(xn).astype(mx.float32)).astype(self.compute_dtype)
            h = h + layer.mlp.down_proj(mid).astype(mx.float32)

            # SnapKV compression using last `obs` prompt queries
            K_l = self.k_per_layer[li]
            k0, v0 = k_rot[0], v[0]  # (G, T, d)
            if T <= self.sink + self.W + K_l:
                ck, cv = k0.astype(self.sdtype), v0.astype(self.sdtype)
            else:
                q_obs = q_rot[0, :, T - obs :, :].reshape(self.n_kv, self.n_rep, obs, self.d_h)
                sc_obs = mx.matmul(q_obs, k0[:, None].transpose(0, 1, 3, 2)) * (self.d_h ** -0.5)
                qp = mx.arange(T - obs, T)[:, None]
                kp = mx.arange(T)[None, :]
                sc_obs = mx.where((kp <= qp)[None, None], sc_obs, -1e9)
                a_obs = mx.softmax(sc_obs, axis=-1)
                imp = _box_pool_1d(mx.mean(a_obs, axis=(1, 2)), self.pool_kernel)  # (G, T)
                cand_mask = (mx.arange(T) >= self.sink) & (mx.arange(T) < T - self.W)
                imp = mx.where(cand_mask[None, :], imp, -1e9)
                top_idx = mx.argsort(-imp, axis=-1)[:, :K_l]  # (G, K_l)
                top_idx = mx.sort(top_idx, axis=-1)
                sk_k, sk_v = k0[:, :self.sink, :], v0[:, :self.sink, :]
                st_k = mx.take_along_axis(k0, top_idx[:, :, None], axis=1)
                st_v = mx.take_along_axis(v0, top_idx[:, :, None], axis=1)
                rg_k, rg_v = k0[:, T - self.W :, :], v0[:, T - self.W :, :]
                ck = mx.concatenate([sk_k, st_k, rg_k], axis=1).astype(self.sdtype)
                cv = mx.concatenate([sk_v, st_v, rg_v], axis=1).astype(self.sdtype)
            mx.eval(h, ck, cv)
            caches.append({"k": ck, "v": cv, "t": T})

        h_last = mx.fast.rms_norm(h[:, -1:, :], m.norm.weight.astype(mx.float32), m.norm.eps)
        logits = self._lm_head(h_last).astype(mx.float32)
        mx.eval(logits)
        return logits, caches

    def decode_append(self, token_ids: mx.array, caches: list[dict]) -> mx.array:
        """Append 1 or more tokens (e.g. decode or Turn-2 query) against the compressed KV cache."""
        m = self.model.model
        _, C = token_ids.shape
        offset = caches[0]["t"]
        h = m.embed_tokens(token_ids).astype(mx.float32)
        for li, layer in enumerate(m.layers):
            attn = layer.self_attn
            x = mx.fast.rms_norm(h, layer.input_layernorm.weight.astype(mx.float32), layer.input_layernorm.eps).astype(self.compute_dtype)
            q_raw = attn.q_proj(x).astype(mx.float32).reshape(1, C, self.n_q, self.d_h).transpose(0, 2, 1, 3)
            k_raw = attn.k_proj(x).astype(mx.float32).reshape(1, C, self.n_kv, self.d_h).transpose(0, 2, 1, 3)
            v = attn.v_proj(x).astype(mx.float32).reshape(1, C, self.n_kv, self.d_h).transpose(0, 2, 1, 3)
            q_rot = attn.rope(q_raw, offset=offset)
            k_rot = attn.rope(k_raw, offset=offset)
            ck = mx.concatenate([caches[li]["k"], k_rot[0].astype(self.sdtype)], axis=1)
            cv = mx.concatenate([caches[li]["v"], v[0].astype(self.sdtype)], axis=1)
            caches[li]["k"] = ck
            caches[li]["v"] = cv
            caches[li]["t"] = offset + C
            mask = "causal" if C > 1 else None
            o = mx.fast.scaled_dot_product_attention(q_rot, ck[None].astype(mx.float32), cv[None].astype(mx.float32), scale=attn.scale, mask=mask)
            o_flat = o.transpose(0, 2, 1, 3).reshape(1, C, -1).astype(self.compute_dtype)
            h = h + attn.o_proj(o_flat).astype(mx.float32)
            xn = mx.fast.rms_norm(h, layer.post_attention_layernorm.weight.astype(mx.float32), layer.post_attention_layernorm.eps).astype(self.compute_dtype)
            mid = (nn.silu(layer.mlp.gate_proj(xn).astype(mx.float32)) * layer.mlp.up_proj(xn).astype(mx.float32)).astype(self.compute_dtype)
            h = h + layer.mlp.down_proj(mid).astype(mx.float32)
        h_n = mx.fast.rms_norm(h, m.norm.weight.astype(mx.float32), m.norm.eps)
        logits = self._lm_head(h_n).astype(mx.float32)
        mx.eval(logits)
        return logits

    def eval_decode_tail(self, token_ids: mx.array, eval_start: int, prefill_chunk: int = 512):
        """Full O(T) prefill on [0:eval_start+1] -> compress -> exact autoregressive decode on [eval_start+1:T]."""
        lg0, caches = self.prefill_and_compress(token_ids[:, : eval_start + 1])
        tail = self.decode_append(token_ids[:, eval_start + 1 :], caches)
        return mx.concatenate([lg0, tail], axis=1), caches

    def generate(self, prompt_ids: mx.array, max_new_tokens: int = 24) -> list[int]:
        logits, caches = self.prefill_and_compress(prompt_ids)
        nxt = int(mx.argmax(logits[0, -1]).item())
        out = [nxt]
        for _ in range(max_new_tokens - 1):
            logits = self.decode_append(mx.array([[nxt]], dtype=mx.int32), caches)
            nxt = int(mx.argmax(logits[0, -1]).item())
            out.append(nxt)
        return out
