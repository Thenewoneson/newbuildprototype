"""Streaming per-head attention statistics (blueprint §3.3 tomography).

All window masses use distance d = t - i (d=0 is self). Stats are computed
over 'scored' queries t >= T//2 so every scored query has substantial
history; small-t rows would make locality trivially high.
"""

import numpy as np
import torch

WINDOWS = (16, 64, 256)


class HeadStatAccumulator:
    def __init__(self, n_layers: int, n_heads: int):
        self.n_layers, self.n_heads = n_layers, n_heads
        keys = ["m_self", "m_prev", "m_sink", "e_dist", "entropy", "h_norm", "o_norm"] + [
            f"m{w}" for w in WINDOWS
        ]
        self.sums = {k: np.zeros((n_layers, n_heads)) for k in keys}
        self.count = 0  # scored sequences
        self.rank_samples = {}  # (layer, head) -> list of (r90, r99)
        self.retrieval = {"mass_sum": np.zeros((n_layers, n_heads)), "count": 0}

    @torch.no_grad()
    def add_layer(self, layer: int, A: torch.Tensor, o_heads: torch.Tensor):
        """A: (H, T, T) fp32 on device; o_heads: (H, T, d_h)."""
        H, T, _ = A.shape
        t0 = T // 2
        device = A.device
        t_idx = torch.arange(T, device=device)
        d = t_idx[:, None] - t_idx[None, :]  # (T, T), negative above diagonal

        rows = A[:, t0:, :]  # (H, T-t0, T)
        drow = d[t0:, :]
        def mean_mass(mask):
            return (rows * mask[None].float()).sum(-1).mean(-1)  # (H,)

        self.sums["m_self"][layer] += mean_mass(drow == 0).cpu().numpy()
        self.sums["m_prev"][layer] += mean_mass(drow == 1).cpu().numpy()
        self.sums["m_sink"][layer] += rows[:, :, 0].mean(-1).cpu().numpy()
        for w in WINDOWS:
            self.sums[f"m{w}"][layer] += mean_mass((drow >= 0) & (drow < w)).cpu().numpy()
        self.sums["e_dist"][layer] += (rows * drow.clamp(min=0)[None].float()).sum(-1).mean(-1).cpu().numpy()
        ent = -(rows * (rows + 1e-12).log()).sum(-1)  # (H, T-t0)
        self.sums["entropy"][layer] += ent.mean(-1).cpu().numpy()
        norm = torch.log(t_idx[t0:] + 1).clamp(min=1e-6)
        self.sums["h_norm"][layer] += (ent / norm[None]).mean(-1).cpu().numpy()
        self.sums["o_norm"][layer] += o_heads[:, t0:, :].float().norm(dim=-1).mean(-1).cpu().numpy()

    @torch.no_grad()
    def add_rank(self, layer: int, o_heads: torch.Tensor):
        """Effective rank of per-head outputs over scored rows (CPU SVD)."""
        H, T, _ = o_heads.shape
        rows = o_heads[:, T // 2 :, :].float().cpu()
        for h in range(H):
            s = torch.linalg.svdvals(rows[h])
            energy = (s ** 2).cumsum(0) / (s ** 2).sum().clamp(min=1e-12)
            r90 = int((energy < 0.90).sum().item()) + 1
            r99 = int((energy < 0.99).sum().item()) + 1
            self.rank_samples.setdefault((layer, h), []).append((r90, r99))

    @torch.no_grad()
    def add_retrieval(self, layer: int, A: torch.Tensor, q_positions, src_positions):
        """Mean attention mass from retrieval queries to their source span.

        q_positions: list of lists (per answer, query token idxs);
        src_positions: matching list of source token idxs.
        """
        masses = []
        for qs, ss in zip(q_positions, src_positions):
            if not qs or not ss:
                continue
            sub = A[:, qs, :][:, :, ss]  # (H, |qs|, |ss|)
            masses.append(sub.sum(-1).mean(-1))  # (H,)
        if masses:
            self.retrieval["mass_sum"][layer] += torch.stack(masses).mean(0).cpu().numpy()
            if layer == 0:
                self.retrieval["count"] += 1

    def finalize(self) -> dict:
        out = {k: (v / max(self.count, 1)).tolist() for k, v in self.sums.items()}
        r90 = np.zeros((self.n_layers, self.n_heads))
        r99 = np.zeros((self.n_layers, self.n_heads))
        for (l, h), samples in self.rank_samples.items():
            arr = np.array(samples)
            r90[l, h], r99[l, h] = arr[:, 0].mean(), arr[:, 1].mean()
        out["rank90"] = r90.tolist()
        out["rank99"] = r99.tolist()
        out["retrieval_mass"] = (
            self.retrieval["mass_sum"] / max(self.retrieval["count"], 1)
        ).tolist()
        out["n_sequences"] = self.count
        out["n_retrieval_sequences"] = self.retrieval["count"]
        return out
