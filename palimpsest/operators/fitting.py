"""Candidate memory operators fitted to frozen teacher traces (blueprint §3.4).

Local-window softmax: exact, no training. Gated-delta fast state: trained
per layer on cached q/k/v/o. GQA structure is respected: one delta state
per KV group, per-Q-head query maps reading from the group state.

All errors use the blueprint B.4 metric: sum_t ||o_pred - o_true||^2 /
sum_t ||o_true||^2, per head, teacher-forced.
"""

import math

import torch
import torch.nn.functional as F

EPS = 1e-6


def rms_norm(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


def local_softmax_outputs(q_rot, k_rot, v, window: int, n_rep: int, sink: int = 0):
    """Renormalized causal softmax restricted to the last `window` positions
    (optionally plus the first `sink` positions). q_rot: (H,T,d)."""
    H, T, d = q_rot.shape
    k_full = k_rot.repeat_interleave(n_rep, dim=0)
    v_full = v.repeat_interleave(n_rep, dim=0)
    scores = q_rot @ k_full.transpose(-1, -2) / math.sqrt(d)
    t_idx = torch.arange(T, device=q_rot.device)
    dist = t_idx[:, None] - t_idx[None, :]
    allowed = (dist >= 0) & (dist < window)
    if sink > 0:
        allowed = allowed | ((dist >= 0) & (t_idx[None, :] < sink))
    scores = scores.masked_fill(~allowed[None], float("-inf"))
    return torch.softmax(scores.float(), dim=-1) @ v_full.float()


class GatedDeltaFitter(torch.nn.Module):
    """Per-layer gated delta memory: shared per-KV-group state, per-Q-head reads.

    State S: (B, G, d_k, d_v). Keys/queries are L2-normalized so the delta
    write is a contraction for beta in (0,1): the update S <- gamma*S +
    beta*phi_k(v - S^T phi_k)^T moves the prediction for phi_k by
    beta*||phi_k||^2 toward v, so unit keys keep it stable. No read
    normalizer: mixed-sign features make z.phi_q cross zero (blow-ups);
    the delta rule self-regulates instead. Decay gamma is channel-wise
    with a key-conditioned scalar shift; half-lives init log-spread.
    """

    def __init__(self, n_q: int, n_kv: int, d_h: int, device):
        super().__init__()
        self.n_q, self.n_kv, self.d_h = n_q, n_kv, d_h
        self.n_rep = n_q // n_kv
        eye = torch.eye(d_h, device=device)
        self.w_k = torch.nn.Parameter(eye.repeat(n_kv, 1, 1).clone())
        self.w_q = torch.nn.Parameter(eye.repeat(n_q, 1, 1).clone())
        half_lives = torch.logspace(math.log10(8), math.log10(1024), d_h).to(device)
        rate = torch.log(torch.tensor(2.0)) / half_lives
        b_gamma = torch.log(torch.expm1(rate))  # softplus^-1
        self.b_gamma = torch.nn.Parameter(b_gamma.repeat(n_kv, 1).clone())
        self.w_gamma = torch.nn.Parameter(torch.zeros(n_kv, d_h, device=device))
        self.b_beta = torch.nn.Parameter(torch.zeros(n_kv, device=device))
        self.w_beta = torch.nn.Parameter(torch.zeros(n_kv, d_h, device=device))
        self.gain = torch.nn.Parameter(torch.ones(n_q, d_h, device=device))

    def gates(self, k_raw):
        """k_raw: (B, G, T, d) -> gamma (B,G,T,d), beta (B,G,T)."""
        shift = torch.einsum("bgtd,gd->bgt", k_raw, self.w_gamma)
        gamma = torch.exp(-F.softplus(self.b_gamma[None, :, None, :] + shift[..., None]))
        beta = torch.sigmoid(self.b_beta[None, :, None] + torch.einsum("bgtd,gd->bgt", k_raw, self.w_beta))
        return gamma, beta

    def features(self, k_raw, q_raw):
        phi_k = F.normalize(torch.einsum("bgtd,gde->bgte", k_raw, self.w_k), dim=-1)
        phi_q = F.normalize(torch.einsum("bhtd,hde->bhte", q_raw, self.w_q), dim=-1)
        return phi_k, phi_q

    def scan(self, S, phi_k, phi_q, v, gamma, beta, mask):
        """One chunk. mask: (B, T) validity. Returns outputs (B, n_q, T, d_v)."""
        B, G, T, dk = phi_k.shape
        dv = v.shape[-1]
        BG = B * G
        S_bg = S.reshape(BG, dk, dv)
        pk_bg = phi_k.reshape(BG, T, dk)
        vt_bg = v.reshape(BG, T, dv)
        gt_bg = gamma.reshape(BG, T, dk)
        bt_bg = (beta * mask[:, None, :]).reshape(BG, T)
        pq_bg = phi_q.reshape(BG, self.n_rep, T, dk)
        outs = []
        for t in range(T):
            pk = pk_bg[:, t]
            pred = torch.bmm(pk.unsqueeze(1), S_bg).squeeze(1)
            err = vt_bg[:, t] - pred
            S_bg = (
                gt_bg[:, t].unsqueeze(2) * S_bg
                + (bt_bg[:, t].unsqueeze(1) * pk).unsqueeze(2) * err.unsqueeze(1)
            )
            outs.append(torch.bmm(pq_bg[:, :, t], S_bg))
        out = torch.stack(outs, dim=2).reshape(B, self.n_q, T, dv)
        return out * self.gain[None, :, None, :], S_bg.reshape(B, G, dk, dv)

    def init_state(self, B, device):
        return torch.zeros(B, self.n_kv, self.d_h, self.d_h, device=device)


def normalized_error(pred, true, mask):
    """Per-head B.4 error. pred/true: (B,H,T,d), mask: (B,T)."""
    m = mask[:, None, :, None]
    num = ((pred - true) * m).pow(2).sum(dim=(0, 2, 3))
    den = (true * m).pow(2).sum(dim=(0, 2, 3)) + EPS
    return (num / den).cpu()


def fit_delta_layer(fitter, batch, targets, mask, epochs, chunk, lr, log_prefix=""):
    """Train fitter on teacher-forced traces.

    batch: dict with q_raw (B,Hq,T,d), k_raw (B,G,T,d), v (B,G,T,d).
    targets: (B,Hq,T,d) — what the delta read should produce.
    """
    opt = torch.optim.Adam(fitter.parameters(), lr=lr)
    B, _, T, _ = batch["q_raw"].shape
    d = batch["q_raw"].shape[-1]
    n_chunks = math.ceil(T / chunk)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * n_chunks, eta_min=lr * 0.1)
    n_valid = mask.sum().clamp(min=1) * d
    var = (targets * mask[:, None, :, None]).pow(2).sum(dim=(0, 2, 3)) / n_valid + EPS

    for ep in range(epochs):
        S = fitter.init_state(B, targets.device)
        total = 0.0
        for c in range(n_chunks):
            sl = slice(c * chunk, min((c + 1) * chunk, T))
            phi_k, phi_q = fitter.features(batch["k_raw"][:, :, sl], batch["q_raw"][:, :, sl])
            gamma, beta = fitter.gates(batch["k_raw"][:, :, sl])
            out, S = fitter.scan(S, phi_k, phi_q, batch["v"][:, :, sl], gamma, beta, mask[:, sl])
            m = mask[:, None, sl, None]
            sq = ((out - targets[:, :, sl]) * m).pow(2).sum(dim=(0, 2, 3)) / n_valid
            loss = (sq / var).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fitter.parameters(), 1.0)
            opt.step()
            sched.step()
            S = S.detach()
            total += loss.item()
        if ep == 0 or ep == epochs - 1:
            print(f"  {log_prefix}epoch {ep:02d} rel-loss {total / n_chunks:.4f}", flush=True)
    return fitter


@torch.no_grad()
def eval_delta_layer(fitter, batch, mask, chunk=256):
    """Teacher-forced delta outputs for a batch (no grad)."""
    B, _, T, _ = batch["q_raw"].shape
    S = fitter.init_state(B, batch["q_raw"].device)
    outs = []
    for c in range(math.ceil(T / chunk)):
        sl = slice(c * chunk, min((c + 1) * chunk, T))
        phi_k, phi_q = fitter.features(batch["k_raw"][:, :, sl], batch["q_raw"][:, :, sl])
        gamma, beta = fitter.gates(batch["k_raw"][:, :, sl])
        out, S = fitter.scan(S, phi_k, phi_q, batch["v"][:, :, sl], gamma, beta, mask[:, sl])
        outs.append(out)
    return torch.cat(outs, dim=2)
