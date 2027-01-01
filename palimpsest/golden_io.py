"""Golden-cache batch loading shared by fitting/eval scripts."""

import torch

from palimpsest.common import GOLDEN

MAX_T = 1024
EVAL_IDX = {9, 10, 11, 21, 22, 23, 30, 31}


def load_layer(layer, meta, device):
    """Returns padded (batch, mask, retr_mask) tuples for train/eval splits."""
    data = {"train": [], "eval": []}
    for s in meta["sequences"]:
        d = torch.load(GOLDEN / f"L{layer:02d}" / f"S{s['idx']:02d}.pt", weights_only=True)
        split = "eval" if s["idx"] in EVAL_IDX else "train"
        data[split].append((s, d))

    def to_batch(entries):
        B = len(entries)
        n_q, _, d_h = entries[0][1]["q_raw"].shape
        n_kv = entries[0][1]["k_raw"].shape[0]
        batch = {
            "q_raw": torch.zeros(B, n_q, MAX_T, d_h),
            "q_rot": torch.zeros(B, n_q, MAX_T, d_h),
            "k_raw": torch.zeros(B, n_kv, MAX_T, d_h),
            "k_rot": torch.zeros(B, n_kv, MAX_T, d_h),
            "v": torch.zeros(B, n_kv, MAX_T, d_h),
            "o": torch.zeros(B, n_q, MAX_T, d_h),
        }
        mask = torch.zeros(B, MAX_T)
        retr_mask = torch.zeros(B, MAX_T)
        for b, (s, d) in enumerate(entries):
            T = s["n_tokens"]
            for key, src in (("q_raw", "q_raw"), ("q_rot", "q_rot"), ("k_raw", "k_raw"),
                             ("k_rot", "k_rot"), ("v", "v"), ("o", "o_heads")):
                batch[key][b, :, :T] = d[src].float()
            mask[b, :T] = 1.0
            for r in s.get("retrieval", []):
                for p in r["q_positions"]:
                    retr_mask[b, p] = 1.0
        return ({k: t.to(device) for k, t in batch.items()},
                mask.to(device), retr_mask.to(device))

    return to_batch(data["train"]), to_batch(data["eval"])
