"""Strictly disjoint wikitext-2 TRAIN + synthetic retrieval sequence builders for Phase-5."""

from __future__ import annotations

import random

import numpy as np
from datasets import load_dataset


def _load_wikitext_train_articles(min_chars: int = 2000) -> list[str]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    articles: list[str] = []
    buf: list[str] = []
    for row in ds:
        line = row["text"]
        if line.startswith(" = ") and not line.startswith(" = = ") and buf:
            txt = "".join(buf)
            if len(txt) > min_chars:
                articles.append(txt)
            buf = [line]
        else:
            buf.append(line)
    if buf:
        txt = "".join(buf)
        if len(txt) > min_chars:
            articles.append(txt)
    return articles


def build_disjoint_train_sequences(
    tokenizer,
    n_prose: int,
    n_needle: int,
    seq_len: int,
    seed: int = 202,
) -> np.ndarray:
    """Build (N, seq_len) int32 training sequences strictly from wikitext-2 TRAIN split + synthetic tasks.

    Training vocabulary/templates are strictly disjoint from palimpsest/mlx_x0/ruler.py.
    """
    articles = _load_wikitext_train_articles(min_chars=2000)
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
