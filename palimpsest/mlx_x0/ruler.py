"""Deterministic RULER-style & Multi-Turn NIAH long-context benchmarks (4K..128K).

All entity words, templates, and filler articles are strictly disjoint from the
admission-gate / recovery training sets (uses held-out wikitext-test documents as filler).

Tasks:
  1. S-NIAH: Single-key Needle-in-a-Haystack at varied depths (10%, 30%, 50%, 70%, 90%)
  2. MK-NIAH: Multi-key NIAH (4 needles embedded; query targets 1 specific key)
  3. MV-NIAH: Multi-value NIAH (3 distinct values for the same key; must recall all 3)
  4. VT: Variable Tracking (4-hop assignment chain spread across the haystack)
  5. MT-NIAH: Multi-Turn NIAH (Turn 1 asks Needle A; Turn 2 asks Needle B AFTER compression!)
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from palimpsest.data_mix import wikitext_documents

# Strictly disjoint from scripts/33_train_admission_gate.py training nouns/adjectives!
_EVAL_ADJS = [
    "silver", "crimson", "emerald", "golden", "frost", "shadow", "crystal", "iron",
    "obsidian", "ivory", "sapphire", "ochre", "vermilion", "marble", "azure", "jade",
]
_EVAL_NOUNS = [
    "falcon", "prism", "voyager", "summit", "canyon", "comet", "nexus", "monolith",
    "spire", "horizon", "tundra", "eclipse", "bastion", "pendulum", "solstice", "cipher",
]


@dataclass
class RulerCase:
    task: str
    context_len: int
    depth: float
    prompt: str
    expected: list[str]
    turn2_suffix: str | None = None
    turn2_expected: list[str] | None = None


def _build_filler_tokens(tokenizer, target_len: int, seed: int) -> list[int]:
    docs = wikitext_documents()  # held-out test split documents!
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    toks: list[int] = []
    idx = 0
    while len(toks) < target_len + 256:
        d = docs[order[idx % len(order)]]
        toks.extend(tokenizer.encode(d, add_special_tokens=False))
        idx += 1
    return toks


def build_ruler_suite(
    tokenizer,
    context_len: int,
    n_sniah: int = 5,
    n_mkniah: int = 4,
    n_mvniah: int = 3,
    n_vt: int = 3,
    n_mtniah: int = 4,
    seed: int = 777,
) -> list[RulerCase]:
    rng = random.Random(seed + context_len)
    cases: list[RulerCase] = []

    def rand_key(used: set[str]) -> str:
        while True:
            k = f"{rng.choice(_EVAL_ADJS)}-{rng.choice(_EVAL_NOUNS)}"
            if k not in used:
                used.add(k)
                return k

    def splice_prompt(filler: list[int], needles: list[tuple[float, str]], tail: str) -> str:
        tail_toks = tokenizer.encode(tail, add_special_tokens=False)
        body_len = max(256, context_len - len(tail_toks))
        body = list(filler[:body_len])
        for depth, n_txt in needles:
            n_toks = tokenizer.encode(n_txt, add_special_tokens=False)
            pos = int(body_len * depth)
            pos = max(32, min(body_len - len(n_toks) - 32, pos))
            body[pos : pos + len(n_toks)] = n_toks
        return tokenizer.decode(body + tail_toks)

    # 1. S-NIAH across evenly spaced depths
    depths = [0.10, 0.30, 0.50, 0.70, 0.88][:n_sniah]
    for i, d in enumerate(depths):
        filler = _build_filler_tokens(tokenizer, context_len, seed=1000 + i * 17 + context_len)
        key = rand_key(set())
        val = str(rng.randint(1000000, 9999999))
        needle = f"\n\nImportant fact: The special magic number for {key} is: {val}.\n\n"
        tail = f"\n\nQuestion: What is the special magic number for {key}?\nAnswer: The special magic number for {key} is:"
        prompt = splice_prompt(filler, [(d, needle)], tail)
        cases.append(RulerCase("S-NIAH", context_len, d, prompt, [val]))

    # 2. MK-NIAH (4 keys embedded, ask for 1)
    for i in range(n_mkniah):
        filler = _build_filler_tokens(tokenizer, context_len, seed=2000 + i * 19 + context_len)
        used: set[str] = set()
        kvs = [(rand_key(used), str(rng.randint(1000000, 9999999))) for _ in range(4)]
        needles = [
            (0.12 + 0.23 * j, f"\n\nImportant fact: The special magic number for {k} is: {v}.\n\n")
            for j, (k, v) in enumerate(kvs)
        ]
        target_j = i % 4
        tk, tv = kvs[target_j]
        tail = f"\n\nQuestion: What is the special magic number for {tk}?\nAnswer: The special magic number for {tk} is:"
        prompt = splice_prompt(filler, needles, tail)
        cases.append(RulerCase("MK-NIAH", context_len, 0.12 + 0.23 * target_j, prompt, [tv]))

    # 3. MV-NIAH (3 values for same key across depths)
    for i in range(n_mvniah):
        filler = _build_filler_tokens(tokenizer, context_len, seed=3000 + i * 23 + context_len)
        key = rand_key(set())
        vals = [str(rng.randint(100000, 999999)) for _ in range(3)]
        needles = [
            (0.15 + 0.30 * j, f"\n\nImportant fact: One special magic number for {key} is: {v}.\n\n")
            for j, v in enumerate(vals)
        ]
        tail = f"\n\nQuestion: List all three special magic numbers for {key}.\nAnswer: The three special magic numbers for {key} are:"
        prompt = splice_prompt(filler, needles, tail)
        cases.append(RulerCase("MV-NIAH", context_len, 0.45, prompt, vals))

    # 4. VT (4-hop variable tracking)
    var_sets = [
        ("VAR_A", "VAR_B", "VAR_C", "VAR_D"),
        ("REG_P", "REG_Q", "REG_R", "REG_S"),
        ("SIG_W", "SIG_X", "SIG_Y", "SIG_Z"),
    ]
    for i in range(n_vt):
        filler = _build_filler_tokens(tokenizer, context_len, seed=4000 + i * 29 + context_len)
        v0, v1, v2, v3 = var_sets[i % len(var_sets)]
        val = str(rng.randint(10000, 99999))
        needles = [
            (0.12, f"\n\nASSIGN {v0} = {val}.\n\n"),
            (0.35, f"\n\nASSIGN {v1} = {v0}.\n\n"),
            (0.58, f"\n\nASSIGN {v2} = {v1}.\n\n"),
            (0.80, f"\n\nASSIGN {v3} = {v2}.\n\n"),
        ]
        tail = f"\n\nQuestion: After all assignments, what is the integer value of {v3}?\nAnswer: {v3} ="
        prompt = splice_prompt(filler, needles, tail)
        cases.append(RulerCase("VT", context_len, 0.12, prompt, [val]))

    # 5. Multi-Turn NIAH (Turn 1 queries Needle A; Turn 2 queries Needle B!)
    for i in range(n_mtniah):
        filler = _build_filler_tokens(tokenizer, context_len, seed=5000 + i * 31 + context_len)
        used = set()
        kA, vA = rand_key(used), str(rng.randint(1000000, 9999999))
        kB, vB = rand_key(used), str(rng.randint(1000000, 9999999))
        dA, dB = (0.20, 0.65) if i % 2 == 0 else (0.70, 0.18)
        needles = [
            (dA, f"\n\nImportant fact: The special magic number for {kA} is: {vA}.\n\n"),
            (dB, f"\n\nImportant fact: The special magic number for {kB} is: {vB}.\n\n"),
        ]
        tail1 = f"\n\nQuestion 1: What is the special magic number for {kA}?\nAnswer 1: The special magic number for {kA} is:"
        prompt1 = splice_prompt(filler, needles, tail1)
        turn2 = f" {vA}.\n\nQuestion 2: What is the special magic number for {kB}?\nAnswer 2: The special magic number for {kB} is:"
        cases.append(RulerCase("MT-NIAH", context_len, dB, prompt1, [vA], turn2_suffix=turn2, turn2_expected=[vB]))

    return cases


def score_prediction(pred_text: str, expected: list[str]) -> float:
    """Fraction of expected target strings found verbatim in pred_text."""
    if not expected:
        return 1.0
    hits = sum(1 for e in expected if e in pred_text)
    return hits / float(len(expected))
