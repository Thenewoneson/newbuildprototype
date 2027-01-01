"""Calibration mixture: prose, code, and synthetic retrieval (MQAR-style).

Held-out material never overlaps calibration material: prose uses different
wikitext articles, code uses different stdlib files, synthetic uses a
different RNG stream.
"""

import random
import sysconfig
from pathlib import Path

WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
    "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
    "xray yankee zulu amber basil cedar dahlia elm fern garnet hazel iris jade"
).split()


def wikitext_documents() -> list[str]:
    """Wikitext-2 raw test split, merged into per-article documents."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    docs, current = [], []
    for line in ds["text"]:
        if line.startswith(" = ") and not line.startswith(" = = ") and current:
            docs.append("".join(current))
            current = []
        current.append(line)
    if current:
        docs.append("".join(current))
    return [d for d in docs if len(d) > 2000]


def wikitext_train_documents() -> list[str]:
    """Wikitext-2 raw TRAIN split, per-article documents. Calibration-only:
    held-out eval uses TEST-split docs, so train split is disjoint by
    construction (fold v4 data expansion, prereg v3→v4)."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    docs, current = [], []
    for line in ds["text"]:
        if line.startswith(" = ") and not line.startswith(" = = ") and current:
            docs.append("".join(current))
            current = []
        current.append(line)
    if current:
        docs.append("".join(current))
    return [d for d in docs if len(d) > 2000]


def stdlib_code_documents(min_chars: int = 4000, max_files: int = 200) -> list[str]:
    """Python stdlib source files as real code documents."""
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(stdlib.glob("*.py"))[:max_files]
    docs = []
    for p in files:
        try:
            text = p.read_text(errors="ignore")
        except OSError:
            continue
        if len(text) >= min_chars:
            docs.append(text)
    return docs


def mqar_document(n_pairs: int, n_queries: int, rng: random.Random,
                  filler_words: int = 550) -> dict:
    """Multi-query associative recall: KEY=VALUE registry early, long filler,
    recall queries at the end — so retrieval distance is large.

    Tracks character spans of each queried value at its registry site
    (retrieval source) and its recall site (retrieval answer) so evaluation
    can locate retrieval-critical tokens exactly.
    """
    keys = rng.sample(WORDS, min(n_pairs, len(WORDS)))
    pairs = {k: f"{rng.randint(100, 999)}" for k in keys}

    parts = ["Registry of assignments:\n"]
    registry_span = {}
    offset = len(parts[0])
    for k, v in pairs.items():
        line = f"{k} = {v}\n"
        registry_span[k] = (offset + len(f"{k} = "), offset + len(f"{k} = ") + len(v))
        parts.append(line)
        offset += len(line)

    filler = "Notes: " + " ".join(rng.choice(WORDS) for _ in range(filler_words)) + ".\n"
    parts.append(filler)
    offset += len(filler)

    queried = rng.sample(keys, min(n_queries, len(keys)))
    qa = []
    for k in queried:
        prefix = f"Recall {k} = "
        line = prefix + pairs[k] + "\n"
        qa.append({
            "key": k,
            "value": pairs[k],
            "registry_char_span": registry_span[k],
            "recall_char_span": (offset + len(prefix), offset + len(prefix) + len(pairs[k])),
        })
        parts.append(line)
        offset += len(line)

    return {"text": "".join(parts), "qa": qa}


def build_mixture(n_prose: int, n_code: int, n_synth: int, seed: int, skip: int = 0):
    """Deterministic mixture; `skip` offsets document choice so two calls
    with different skips share no documents."""
    rng = random.Random(seed)
    prose = wikitext_documents()
    code = stdlib_code_documents()
    items = []
    for i in range(n_prose):
        items.append({"kind": "prose", "text": prose[(skip + i) % len(prose)]})
    for i in range(n_code):
        items.append({"kind": "code", "text": code[(skip + i) % len(code)]})
    for _ in range(n_synth):
        # Sized to fit MAX_T=1024 with every recall line intact: registry
        # ~100 tok, filler ~650 tok, recalls ~60 tok.
        doc = mqar_document(n_pairs=rng.randint(12, 18), n_queries=6, rng=rng,
                            filler_words=380)
        items.append({"kind": "synth", "text": doc["text"], "qa": doc["qa"]})
    return items
