"""Stateful decode: the PalimpsestState embryo (blueprint §7.9).

Per converted layer, sequence state is bounded:
  - delta state S per KV group (d_k × d_v) + trained gates,
  - local ring buffer (last WINDOW k_rot/v) + SINK earliest positions,
  - innovation store: STORE_K slots per group, admitted by
    bounded-novelty × trained-innovation with min-score eviction.

The novelty signal here is the DEPLOYED variant: cosine distance to kept
keys only (ring ∪ sinks ∪ store), not full history (task 18 re-validates).
All reads are strictly causal; nothing grows with context length.
"""

import math

import torch
import torch.nn.functional as F

WINDOW, SINK, STORE_K = 64, 4, 128
NOVELTY_RESERVOIR = 512  # bounded stand-in for full-history novelty comparison


class LayerState:
    """Bounded per-layer sequence state for one converted layer.

    Dedupe contract (matches the batch union mask): a position is read from
    exactly one place — sinks only once it has left the ring; store slots
    only if outside both the ring and the sink range.
    """

    def __init__(self, fitter, n_q, n_kv, d_h, device, store_enabled=True,
                 read_fitter=None, sharp=None, n_store: int = STORE_K):
        self.fitter = fitter  # drives admission (innovation) gates/features
        self.read_fitter = read_fitter or fitter  # drives the output delta read
        self.sharp = sharp  # optional (eta, w_mass, b_mass, b_sink, b_store) sharpened read
        self.n_q, self.n_kv, self.d_h = n_q, n_kv, d_h
        self.n_rep = n_q // n_kv
        self.n_store = int(n_store)
        self.store_enabled = bool(store_enabled and self.n_store > 0)
        self.device = device
        self.S = torch.zeros(n_kv, d_h, d_h, device=device)  # read-track state
        self.S_adm = torch.zeros(n_kv, d_h, d_h, device=device)  # admission track
        # ring/sink/store hold k_rot (RoPE at absolute position) and v
        self.ring_k = torch.zeros(n_kv, WINDOW, d_h, device=device)
        self.ring_v = torch.zeros(n_kv, WINDOW, d_h, device=device)
        self.ring_len = 0
        self.ring_ptr = 0
        self.sink_k = torch.zeros(n_kv, SINK, d_h, device=device)
        self.sink_v = torch.zeros(n_kv, SINK, d_h, device=device)
        self.store_k = torch.zeros(n_kv, self.n_store, d_h, device=device)
        self.store_v = torch.zeros(n_kv, self.n_store, d_h, device=device)
        self.store_score = torch.full((n_kv, self.n_store), -1.0, device=device)
        self.store_pos = torch.full((n_kv, self.n_store), -1, dtype=torch.long, device=device)
        # novelty reservoir: uniform sample of normalized past keys.
        # Bounded replacement for full-history comparison — without it,
        # repeated junk looks novel because its duplicates were never kept.
        self.res_k = torch.zeros(n_kv, NOVELTY_RESERVOIR, d_h, device=device)
        self.res_n = 0
        self._rng = torch.Generator(device="cpu").manual_seed(1234)
        self.t = 0

    def state_bytes(self):
        tensors = [self.S, self.ring_k, self.ring_v, self.sink_k, self.sink_v,
                   self.store_k, self.store_v, self.store_score]
        return sum(x.numel() * x.element_size() for x in tensors)

    def _ring_start(self):
        """Absolute position of the oldest ring entry (before current step)."""
        return max(0, self.t - self.ring_len)

    def _sink_view(self, g):
        """Sink entries not currently duplicated by the ring."""
        n_sink = min(self.t, SINK)
        cut = min(n_sink, self._ring_start())
        return self.sink_k[g, :cut], self.sink_v[g, :cut]

    def _store_view(self, g):
        """Store slots outside ring range and sink range."""
        live = (self.store_pos[g] >= SINK) & (self.store_pos[g] < self._ring_start())
        return self.store_k[g][live], self.store_v[g][live]

    def _kept_keys(self, g):
        """Keys currently held for group g (for bounded novelty)."""
        parts = []
        sk, _ = self._sink_view(g)
        if len(sk):
            parts.append(sk)
        if self.ring_len > 0:
            parts.append(self.ring_k[g, : self.ring_len])
        if self.store_enabled:
            stk, _ = self._store_view(g)
            if len(stk):
                parts.append(stk)
        if not parts:
            return None
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def step(self, q_raw, k_raw, q_rot, k_rot, v, return_parts=False):
        """One token. q_*: (n_q, d_h); k_*/v: (n_kv, d_h).
        Returns per-head output (n_q, d_h) = subset softmax + delta read,
        or (subset, delta) separately when return_parts=True."""
        def delta_write(fit, S):
            phi_k = F.normalize(torch.einsum("gd,gde->ge", k_raw, fit.w_k), dim=-1)
            shift = torch.einsum("gd,gd->g", k_raw, fit.w_gamma)
            gamma = torch.exp(-F.softplus(fit.b_gamma + shift[:, None]))
            beta = torch.sigmoid(fit.b_beta + torch.einsum("gd,gd->g", k_raw, fit.w_beta))
            pred = torch.einsum("gk,gkv->gv", phi_k, S)
            err = v - pred
            S = gamma[:, :, None] * S + beta[:, None, None] * phi_k[..., None] * err[:, None, :]
            return S, err

        # admission track: innovation from the (frozen) admission fitter
        self.S_adm, err_adm = delta_write(self.fitter, self.S_adm)
        innovation = err_adm.norm(dim=-1)  # (n_kv,)

        # novelty vs the reservoir (bounded full-history proxy), computed
        # BEFORE inserting the current key
        novelty = torch.ones(self.n_kv, device=self.device)
        kn = F.normalize(k_raw, dim=-1)
        for g in range(self.n_kv):
            if self.res_n > 0:
                sim = (self.res_k[g, : min(self.res_n, NOVELTY_RESERVOIR)] @ kn[g]).max()
                novelty[g] = 1.0 - sim
        # reservoir-sample the current key
        if self.res_n < NOVELTY_RESERVOIR:
            self.res_k[:, self.res_n] = kn
        else:
            j = int(torch.randint(0, self.res_n + 1, (1,), generator=self._rng).item())
            if j < NOVELTY_RESERVOIR:
                self.res_k[:, j] = kn
        self.res_n += 1

        # read track: state evolves under the read fitter's own dynamics
        self.S, _ = delta_write(self.read_fitter, self.S)

        # -- store admission (score-evicting, per group)
        if self.store_enabled:
            score = novelty * innovation
            for g in range(self.n_kv):
                slot = int(self.store_score[g].argmin().item())
                if score[g] > self.store_score[g, slot]:
                    self.store_k[g, slot] = k_rot[g]
                    self.store_v[g, slot] = v[g]
                    self.store_score[g, slot] = score[g]
                    self.store_pos[g, slot] = self.t

        # -- ring/sink insert (current token becomes attendable to itself)
        if self.t < SINK:
            self.sink_k[:, self.t] = k_rot
            self.sink_v[:, self.t] = v
        self.ring_k[:, self.ring_ptr] = k_rot
        self.ring_v[:, self.ring_ptr] = v
        self.ring_ptr = (self.ring_ptr + 1) % WINDOW
        self.ring_len = min(self.ring_len + 1, WINDOW)
        self.t += 1

        # -- subset softmax read over sinks ∪ ring ∪ store (deduped), vectorized per KV group
        outs = torch.zeros(self.n_q, self.d_h, device=self.device, dtype=v.dtype)
        b_sink = None if self.sharp is None else getattr(self.sharp, "b_sink", None)
        b_store = None if self.sharp is None else getattr(self.sharp, "b_store", None)
        for g in range(self.n_kv):
            sk, sv = self._sink_view(g)
            n_sk = len(sk)
            rg_k = self.ring_k[g, : self.ring_len]
            rg_v = self.ring_v[g, : self.ring_len]
            n_rg = len(rg_k)
            ks, vs = [sk, rg_k], [sv, rg_v]
            n_st = 0
            if self.store_enabled:
                stk, stv = self._store_view(g)
                n_st = len(stk)
                if n_st:
                    ks.append(stk)
                    vs.append(stv)
            K = torch.cat([x for x in ks if len(x)], dim=0)
            V = torch.cat([x for x in vs if len(x)], dim=0)
            hs = slice(g * self.n_rep, (g + 1) * self.n_rep)
            logits = (q_rot[hs] @ K.T) / math.sqrt(self.d_h)  # (n_rep, P)
            if self.sharp is not None:
                logits = self.sharp.eta[hs, None] * logits
                if b_sink is not None and n_sk:
                    logits[:, :n_sk] = logits[:, :n_sk] + b_sink[hs, None]
                if b_store is not None and n_st:
                    logits[:, n_sk + n_rg :] = logits[:, n_sk + n_rg :] + b_store[hs, None]
            w = torch.softmax(logits.float(), dim=-1)
            o = w @ V.float()
            if self.sharp is not None:
                mu = torch.sigmoid(
                    (q_raw[hs] * self.sharp.w_mass[hs]).sum(dim=-1) / math.sqrt(self.d_h)
                    + self.sharp.b_mass[hs]
                )
                o = mu[:, None] * o
            outs[hs] = o.to(outs.dtype)

        # -- delta read (read fitter's query map, gain, state)
        rf = self.read_fitter
        phi_q = F.normalize(torch.einsum("hd,hde->he", q_raw, rf.w_q), dim=-1)
        pq = phi_q.view(self.n_kv, self.n_rep, self.d_h)
        delta_out = torch.einsum("ghk,gkv->ghv", pq, self.S).reshape(
            self.n_q, self.d_h) * rf.gain
        if return_parts:
            return outs, delta_out
        return outs + delta_out

    @torch.no_grad()
    def replay_batch(self, q_raw, k_raw, q_rot, k_rot, v, chunk=256):
        """Batch-prefill replay: advance a FRESH state over T tokens exactly as
        T step() calls would, without computing per-step outputs. Returns
        (store_idx, delta_out): per-step store contents (n_kv, T, STORE_K)
        int16 for the batch gather read, and the read track's per-step delta
        outputs (n_q, T, d_h). On return self IS the post-prefill state.

        Ring/sinks are pure slicing (batched at the end); the admission
        recurrence, reservoir, and score eviction are sequential over T and
        reuse step()'s exact per-step expressions so every admission/eviction
        decision (and every reservoir RNG draw) matches the serial path
        bitwise. The read track is a chunked fitter scan — outputs and S are
        fp-reorder close to step()'s, never decision-relevant.
        q_raw/q_rot: (n_q, T, d_h); k_raw/k_rot/v: (n_kv, T, d_h)."""
        assert self.t == 0, "replay_batch prefills a fresh state"
        T = v.shape[1]
        assert T <= torch.iinfo(torch.int16).max, "store_idx is int16"
        fit = self.fitter
        store_idx = torch.full((self.n_kv, T, max(1, self.n_store)), -1,
                               dtype=torch.int16, device=self.device)
        for t in range(T):
            k_t, v_t = k_raw[:, t], v[:, t]
            # admission track — identical expressions to step()/delta_write
            phi_k = F.normalize(torch.einsum("gd,gde->ge", k_t, fit.w_k), dim=-1)
            shift = torch.einsum("gd,gd->g", k_t, fit.w_gamma)
            gamma = torch.exp(-F.softplus(fit.b_gamma + shift[:, None]))
            beta = torch.sigmoid(fit.b_beta + torch.einsum("gd,gd->g", k_t, fit.w_beta))
            pred = torch.einsum("gk,gkv->gv", phi_k, self.S_adm)
            err = v_t - pred
            self.S_adm = (gamma[:, :, None] * self.S_adm
                          + beta[:, None, None] * phi_k[..., None] * err[:, None, :])
            innovation = err.norm(dim=-1)  # (n_kv,)
            # novelty vs the reservoir, BEFORE inserting the current key
            kn = F.normalize(k_t, dim=-1)
            novelty = torch.ones(self.n_kv, device=self.device)
            for g in range(self.n_kv):
                if self.res_n > 0:
                    sim = (self.res_k[g, : min(self.res_n, NOVELTY_RESERVOIR)] @ kn[g]).max()
                    novelty[g] = 1.0 - sim
            if self.res_n < NOVELTY_RESERVOIR:
                self.res_k[:, self.res_n] = kn
            else:
                j = int(torch.randint(0, self.res_n + 1, (1,), generator=self._rng).item())
                if j < NOVELTY_RESERVOIR:
                    self.res_k[:, j] = kn
            self.res_n += 1
            # store admission (score-evicting) + per-step contents snapshot
            if self.store_enabled:
                score = novelty * innovation
                for g in range(self.n_kv):
                    slot = int(self.store_score[g].argmin().item())
                    if score[g] > self.store_score[g, slot]:
                        self.store_k[g, slot] = k_rot[g, t]
                        self.store_v[g, slot] = v_t[g]
                        self.store_score[g, slot] = score[g]
                        self.store_pos[g, slot] = t
                store_idx[:, t] = self.store_pos.to(torch.int16)

        # -- ring/sinks: pure slicing, batched (sequential end state exactly)
        n_sink = min(T, SINK)
        self.sink_k[:, :n_sink] = k_rot[:, :n_sink]
        self.sink_v[:, :n_sink] = v[:, :n_sink]
        n_ring = min(T, WINDOW)
        slots = torch.arange(T - n_ring, T, device=self.device) % WINDOW
        self.ring_k[:, slots] = k_rot[:, T - n_ring :]
        self.ring_v[:, slots] = v[:, T - n_ring :]
        self.ring_len = n_ring
        self.ring_ptr = T % WINDOW
        self.t = T

        # -- read track: chunked scan (eval_delta_layer style), keep final S
        rf = self.read_fitter
        S = self.S[None]
        outs = []
        for c in range(math.ceil(T / chunk)):
            sl = slice(c * chunk, min((c + 1) * chunk, T))
            phi_k_r, phi_q_r = rf.features(k_raw[None][:, :, sl], q_raw[None][:, :, sl])
            gamma_r, beta_r = rf.gates(k_raw[None][:, :, sl])
            mask = torch.ones(1, sl.stop - sl.start, device=self.device)
            out, S = rf.scan(S, phi_k_r, phi_q_r, v[None][:, :, sl],
                             gamma_r, beta_r, mask)
            outs.append(out)
        self.S = S[0]
        delta_out = torch.cat(outs, dim=2)[0]  # (n_q, T, d_h)
        return store_idx, delta_out


def batched_subset_read(q_rot, k_rot, v, store_idx, sharp, q_raw, n_rep,
                        chunk=256):
    """Batch subset softmax read over window ∪ sinks ∪ store with decode
    dedupe semantics (train_composite.build_gather), per KV group.
    q_rot/q_raw: (n_q, T, d); k_rot/v: (n_kv, T, d); store_idx: (n_kv, T, K)
    int16. sharp=None gives the plain subset softmax. Returns (n_q, T, d).
    Chunked over query rows only — every row's math is unchanged."""
    from palimpsest.operators.train_composite import build_gather, subset_read
    n_kv, T, d = k_rot.shape
    eta = w_mass = b_mass = b_sink = b_store = None
    if sharp is not None:
        eta, w_mass, b_mass = sharp.eta, sharp.w_mass, sharp.b_mass
        b_sink = getattr(sharp, "b_sink", None)
        b_store = getattr(sharp, "b_store", None)
    per_head = []
    for g in range(n_kv):
        idx, valid = build_gather(store_idx[g], T, k_rot.device)
        hs = slice(g * n_rep, (g + 1) * n_rep)
        k_full = k_rot[g][None].expand(n_rep, T, d)
        v_full = v[g][None].expand(n_rep, T, d)
        rows = []
        for c0 in range(0, T, chunk):
            sl = slice(c0, min(c0 + chunk, T))
            rows.append(subset_read(
                q_rot[hs][:, sl], k_full, v_full, idx[sl], valid[sl],
                None if eta is None else eta[hs],
                None if w_mass is None else w_mass[hs],
                None if b_mass is None else b_mass[hs],
                q_raw[hs][:, sl],
                None if b_sink is None else b_sink[hs],
                None if b_store is None else b_store[hs]))
        per_head.append(torch.cat(rows, dim=1))
    return torch.cat(per_head, dim=0)
