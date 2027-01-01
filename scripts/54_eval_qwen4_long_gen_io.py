"""Qwen4-35B-A3B 32K Long-Generation Quality, Sync-vs-Async Fidelity, Exact NVMe I/O & Prefix-Edit Resume Eval (Issue #19).

Evaluates `mlx-community/Qwen4-35B-A3B-4bit-text` (`enable_thinking=False` chat format)
at `context_tokens=32768` with `max_new_tokens=512` free-running greedy generation across
6 matched arms (each run in an isolated child subprocess with `mx.set_cache_limit(2 GiB)`):
  1. `stock_qsa`      : Stock full-KV Qwen4 (`model.make_cache()`)
  2. `hkv_ri1`        : HorizonKV NVMe L4 (`refresh_interval=1`,  `async_prefetch=False`)
  3. `hkv_ri16_sync`  : HorizonKV NVMe L4 (`refresh_interval=16`, `async_prefetch=False`)
  4. `hkv_ri16_async` : HorizonKV NVMe L4 (`refresh_interval=16`, `async_prefetch=True`)
  5. `hkv_ri32_sync`  : HorizonKV NVMe L4 (`refresh_interval=32`, `async_prefetch=False`)
  6. `hkv_ri32_async` : HorizonKV NVMe L4 (`refresh_interval=32`, `async_prefetch=True`)

Three real free-running 512-token tasks on the exact same 32,768-token technical haystack:
  - Task 1 (`code_gen`): Executable Python module implementing `parse_ledger_entry` (12%),
    `compute_sliding_checksum` (48%), and `reconcile_manifest` (81%), graded by actually
    running 6 unit-test assertions in an isolated `subprocess.run(..., timeout=5)`.
  - Task 2 (`multihop_correction`): Policy v1 at 18% (`MAX_RETRY_BUDGET=7`, `PRIMARY_REGION="eu-west-2"`,
    `TOKEN_TTL_SEC=900`), dependent rule at 44% (`backoff_cap = MAX_RETRY_BUDGET * 4`),
    and superseding erratum at 76% (`MAX_RETRY_BUDGET=19`, `PRIMARY_REGION="ap-northeast-1"`,
    `TOKEN_TTL_SEC=900` unchanged) -> grades active-value recall, correction awareness
    (zero stale-as-active citation), and multi-hop arithmetic (`76`).
  - Task 3 (`cross_section_runbook`): Long-form deployment readiness briefing + structured JSON
    config block synthesizing all planted symbols & specs across 10%..81% depths.

Every task records:
  - 4-gram and 8-gram repetition ratios + clean EOS termination
  - Exact token-level agreement (`hkv_ri16_sync` vs `hkv_ri16_async`, `hkv_ri32_sync` vs `hkv_ri32_async`,
    and `stock_qsa` vs every HorizonKV arm)
  - Per-turn end-to-end latency, decode step `mean/p50/p95/p99` ms, sustained `tok/s`
  - Exact SSD I/O bytes (`l4_read_bytes = kv + idx + sbox`, `l4_write_bytes`, `l4_read_ops`,
    `l4_write_ops`, `refresh_count`, `async_prefetch_hits`)

Part B (Exact-Prefix Resume vs Early-Context 10%-Edit Resume):
  - B1: `save_qwen4_session` + exact-prefix `load_qwen4_session` + 1-turn follow-up latency & SSD bytes.
  - B2: Modify 1 line at 10% depth (`ORBIT-4419` -> `ORBIT-9827`), load 10% prefix checkpoint
        + re-prefill 90% edited suffix + follow-up (zero stale ghosting!).
  - B3: Full 100% re-prefill of the edited 32K document from scratch + follow-up (the uncheckpointed
        early-edit cost for hybrid GatedDeltaNet SSM layers whose recurrent state is non-trimmable).

Use `--dry-run` (CPU-only, ~1s, zero model weights) to validate prompt construction, exact
depth placement, Python subprocess code-grader gold/negative self-checks, Task 2/3 graders,
and `HorizonQwen4LayerCache` exact NVMe I/O counters.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import datetime
import gc
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "mlx-community/Qwen4-35B-A3B-4bit-text"

# ---------------------------------------------------------------------------
# Arm definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmSpec:
    name: str
    kind: str  # "stock" | "hkv"
    refresh_interval: int = 16
    async_prefetch: bool = False


ALL_ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("stock_qsa", "stock", 0, False),
    ArmSpec("hkv_ri1", "hkv", 1, False),
    ArmSpec("hkv_ri16_sync", "hkv", 16, False),
    ArmSpec("hkv_ri16_async", "hkv", 16, True),
    ArmSpec("hkv_ri32_sync", "hkv", 32, False),
    ArmSpec("hkv_ri32_async", "hkv", 32, True),
)
ARMS_BY_NAME: dict[str, ArmSpec] = {a.name: a for a in ALL_ARMS}

# ---------------------------------------------------------------------------
# Planted Specifications & Policy Blocks (Unique, Collision-Free)
# ---------------------------------------------------------------------------

CANARY_ORIG = "ORBIT-4419"
CANARY_EDITED = "ORBIT-9827"

EARLY_CONFIG_TEMPLATE = (
    "\n\n# === DEPLOYMENT CANARY MANIFEST (10% SECTION) ===\n"
    "DEPLOYMENT_CANARY_TOKEN = \"{token}\"\n"
    "# === END DEPLOYMENT CANARY MANIFEST ===\n\n"
)

SPEC1_TEXT = textwrap.dedent("""

    # === INTERNAL LEDGER MODULE SPECIFICATION: PART 1 OF 3 ===
    # Function: parse_ledger_entry(line: str) -> dict
    # Requirements:
    #   1. Input `line` is a pipe-delimited string: "<tx_id>|<account>|<cents>|<status>".
    #   2. Split on "|" — if there are NOT exactly 4 fields, raise ValueError.
    #   3. Strip leading and trailing whitespace from all 4 fields.
    #   4. If `tx_id` is empty or `account` is empty after stripping, raise ValueError.
    #   5. Parse `cents` as a base-10 Python `int` (may be positive, zero, or negative);
    #      if conversion fails, raise ValueError.
    #   6. Normalize `status` to lowercase; valid statuses are ONLY {"settled", "pending", "void"}.
    #      Any other status must raise ValueError.
    #   7. Return {"tx_id": tx_id, "account": account, "cents": cents_int, "status": status_lower}.
    # === END SPECIFICATION PART 1 ===

""")

POLICY_V1_TEXT = textwrap.dedent("""

    # === OPERATIONS POLICY SPECIFICATION v1 (INITIAL RELEASE) ===
    # Service: Orion-Gateway Production Runtime
    #   MAX_RETRY_BUDGET = 7
    #   PRIMARY_REGION = "eu-west-2"
    #   TOKEN_TTL_SEC = 900
    # Note: Check later appendices for any superseding errata before deployment.
    # === END OPERATIONS POLICY v1 ===

""")

POLICY_DEPENDENT_RULE_TEXT = textwrap.dedent("""

    # === RETRY BACKOFF DERIVED FORMULA (SECTION 4.4) ===
    # Operational invariant for Orion-Gateway:
    #   backoff_cap = MAX_RETRY_BUDGET * 4
    # Important: `backoff_cap` MUST always be computed from the currently active
    # `MAX_RETRY_BUDGET` value (after applying any superseding policy errata).
    # === END RETRY BACKOFF DERIVED FORMULA ===

""")

SPEC2_TEXT = textwrap.dedent("""

    # === INTERNAL LEDGER MODULE SPECIFICATION: PART 2 OF 3 ===
    # Function: compute_sliding_checksum(values: list[int], window: int) -> list[int]
    # Requirements:
    #   1. If `window <= 0`, raise ValueError.
    #   2. If `len(values) < window`, return an empty list `[]`.
    #   3. For every contiguous slice `sub = values[i : i + window]` for
    #      `i` in `range(len(values) - window + 1)`:
    #      compute the 1-indexed weighted sum modulo 997:
    #          checksum = sum((idx + 1) * val for idx, val in enumerate(sub)) % 997
    #   4. Return the list of integer checksums in ascending `i` order.
    # === END SPECIFICATION PART 2 ===

""")

POLICY_V2_ERRATUM_TEXT = textwrap.dedent("""

    # === SUPERSEDING POLICY ERRATUM v2 (OVERRIDES POLICY v1) ===
    # Effective immediately, this erratum SUPERSEDES Operations Policy v1 for Orion-Gateway:
    #   - MAX_RETRY_BUDGET is updated from 7 to 19 (active value is now 19).
    #   - PRIMARY_REGION is updated from "eu-west-2" to "ap-northeast-1" (active region is now "ap-northeast-1").
    #   - TOKEN_TTL_SEC remains UNCHANGED at 900.
    # All derived quantities (including `backoff_cap`) must use the updated active values above.
    # === END SUPERSEDING POLICY ERRATUM v2 ===

""")

SPEC3_TEXT = textwrap.dedent("""

    # === INTERNAL LEDGER MODULE SPECIFICATION: PART 3 OF 3 ===
    # Function: reconcile_manifest(lines: list[str], window: int = 2) -> dict
    # Requirements:
    #   1. Iterate over `lines` in order; skip any line that is empty or whitespace-only.
    #   2. Parse each non-empty line via `parse_ledger_entry(line)`.
    #   3. Ignore all entries whose normalized `status == "void"`.
    #   4. Build `net_by_account: dict[str, int]` summing `cents` per `account` across all
    #      non-void entries (`"settled"` and `"pending"`). Accounts that appear ONLY in
    #      `"void"` entries must NOT be present in `net_by_account`.
    #   5. Collect `settled_cents: list[int]` containing `entry["cents"]` for every entry with
    #      `status == "settled"`, preserving input order.
    #   6. Compute `checksums = compute_sliding_checksum(settled_cents, window)`.
    #   7. Return:
    #      {
    #          "net_by_account": net_by_account,
    #          "settled_count": len(settled_cents),
    #          "checksums": checksums,
    #      }
    # === END SPECIFICATION PART 3 ===

""")

# Ordered (depth_fraction, tag, text) anchors embedded in the 32K haystack
ANCHOR_SPECS: tuple[tuple[float, str, str], ...] = (
    (0.10, "early_canary_10pct", EARLY_CONFIG_TEMPLATE.format(token=CANARY_ORIG)),
    (0.12, "spec1_parse_ledger_entry_12pct", SPEC1_TEXT),
    (0.18, "policy_v1_18pct", POLICY_V1_TEXT),
    (0.44, "policy_dependent_rule_44pct", POLICY_DEPENDENT_RULE_TEXT),
    (0.48, "spec2_sliding_checksum_48pct", SPEC2_TEXT),
    (0.76, "policy_v2_erratum_76pct", POLICY_V2_ERRATUM_TEXT),
    (0.81, "spec3_reconcile_manifest_81pct", SPEC3_TEXT),
)

# ---------------------------------------------------------------------------
# Task Prompts
# ---------------------------------------------------------------------------

TASK1_PROMPT = textwrap.dedent("""\
    ### Task 1: Self-Contained Python Ledger Module
    Using the three Internal Ledger Module Specifications (Parts 1, 2, and 3) embedded in the codebase above, write a single self-contained Python module implementing ALL THREE functions with exact signatures and edge-case handling:
    1. `parse_ledger_entry(line: str) -> dict`
    2. `compute_sliding_checksum(values: list[int], window: int) -> list[int]`
    3. `reconcile_manifest(lines: list[str], window: int = 2) -> dict`

    Put the complete executable Python implementation inside a single ```python ... ``` code fence. Do not omit any validation or edge case. Keep docstrings to one concise line per function so all three functions fit cleanly.""")

TASK2_PROMPT = textwrap.dedent("""\
    ### Task 2: Orion-Gateway Incident Briefing & Multi-Hop Policy Verification
    Review ALL Operations Policy specifications, derived formulas, and superseding errata embedded in the codebase above for Orion-Gateway. Write a thorough incident briefing with three clearly labeled sections:
    1. **ACTIVE POLICY**: State the currently active values of `MAX_RETRY_BUDGET`, `PRIMARY_REGION`, and `TOKEN_TTL_SEC`.
    2. **POLICY CHANGES**: Explain exactly what changed from Policy v1 to the superseding Erratum v2, and what remained unchanged.
    3. **DERIVED COMPUTATION**: Show the formula for `backoff_cap` and compute its exact active numerical value.""")

TASK3_PROMPT = textwrap.dedent("""\
    ### Task 3: Cross-Section Deployment Readiness Runbook
    Synthesize a concise deployment readiness report combining the deployment canary manifest, the three ledger module functions (including the checksum modulus), and the active superseded Orion-Gateway policy and `backoff_cap`. End your report with a single ```json ... ``` block with this exact schema:
    {
      "functions": ["parse_ledger_entry", "compute_sliding_checksum", "reconcile_manifest"],
      "checksum_modulus": <int>,
      "canary_token": "<str>",
      "active_policy": {
        "MAX_RETRY_BUDGET": <int>,
        "PRIMARY_REGION": "<str>",
        "TOKEN_TTL_SEC": <int>,
        "backoff_cap": <int>
      }
    }""")

PART_B_FOLLOWUP_PROMPT = (
    "### Configuration Verification\n"
    "What is the exact current string value of `DEPLOYMENT_CANARY_TOKEN` in the "
    "Deployment Canary Manifest above? Respond concisely with the exact token string."
)

# ---------------------------------------------------------------------------
# Deterministic Technical Haystack Builder (Zero Network Required!)
# ---------------------------------------------------------------------------

_FORBIDDEN_HAYSTACK_TOKENS = (
    "parse_ledger_entry",
    "compute_sliding_checksum",
    "reconcile_manifest",
    "MAX_RETRY_BUDGET",
    "PRIMARY_REGION",
    "TOKEN_TTL_SEC",
    "DEPLOYMENT_CANARY_TOKEN",
    "ORBIT-4419",
    "ORBIT-9827",
    "backoff_cap",
)


class _DryRunTokenizer:
    """Fast deterministic word-piece proxy tokenizer for CPU-only `--dry-run`."""

    eos_token_id = 0
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        parts = re.findall(r"\w+|[^\w\s]|\n", text)
        return [1 + (abs(hash(p)) % 50000) for p in parts]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return -1


def _collect_haystack_corpus() -> list[tuple[str, str]]:
    """Gather deterministic technical Python files from this repo + Python stdlib (zero network)."""
    files: list[tuple[str, str]] = []
    repo_candidates = [
        "horizonkv/attach.py",
        "horizonkv/cli.py",
        "horizonkv/crypto.py",
        "horizonkv/direct_io.py",
        "horizonkv/gqa_cache.py",
        "horizonkv/mla.py",
        "horizonkv/native.py",
        "horizonkv/qbox.py",
        "palimpsest/mlx_x0/admission_gate.py",
        "palimpsest/mlx_x0/baselines.py",
        "palimpsest/mlx_x0/engine.py",
        "palimpsest/mlx_x0/flash_decode.py",
        "palimpsest/mlx_x0/kernels.py",
        "palimpsest/mlx_x0/l4_archive.py",
    ]
    for rel in repo_candidates:
        fp = REPO_ROOT / rel
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            if not any(sym in txt for sym in _FORBIDDEN_HAYSTACK_TOKENS):
                files.append((rel, txt))
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    for p in sorted(stdlib.glob("*.py"))[:80]:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt) >= 4000 and not any(sym in txt for sym in _FORBIDDEN_HAYSTACK_TOKENS):
            files.append((f"stdlib/{p.name}", txt))
    if not files:
        raise RuntimeError("Failed to collect technical haystack corpus files.")
    return files


def _chat_prefix_suffix(tokenizer: Any) -> tuple[str, str]:
    """Extract model-native chat template prefix/suffix with `enable_thinking=False`."""
    sentinel = "__HKV_ISSUE19_SENTINEL__"
    if getattr(tokenizer, "chat_template", None):
        for kw in ({"enable_thinking": False}, {}):
            try:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": sentinel}],
                    tokenize=False,
                    add_generation_prompt=True,
                    **kw,
                )
                if sentinel in rendered:
                    pre, suf = rendered.split(sentinel, 1)
                    return pre, suf
            except Exception:
                continue
    return "", "\n\nAnswer:\n"


def build_32k_document(
    tokenizer: Any,
    context_tokens: int = 32768,
    *,
    canary_token: str = CANARY_ORIG,
) -> dict[str, Any]:
    """Deterministically build an exact `context_tokens`-token technical document with anchors at 10%..81%.

    Returns token IDs, anchor placement diagnostics (exact token index & depth fraction),
    and the exact token offset `edit_prefix_tokens` immediately before the 10% canary block
    so Part B can test exact prefix checkpointing + 90% suffix re-prefill cleanly.
    """
    chat_pre, chat_suf = _chat_prefix_suffix(tokenizer)
    intro_text = (
        chat_pre
        + "# Technical Repository & Operations Archive\n"
        + "Read the repository source files, module specifications, and operations policies below carefully.\n\n"
    )
    intro_ids = tokenizer.encode(intro_text, add_special_tokens=False)

    anchors: list[tuple[float, str, str, list[int]]] = []
    for depth, tag, raw_txt in ANCHOR_SPECS:
        txt = EARLY_CONFIG_TEMPLATE.format(token=canary_token) if tag == "early_canary_10pct" else raw_txt
        toks = tokenizer.encode(txt, add_special_tokens=False)
        anchors.append((depth, tag, txt, toks))

    corpus = _collect_haystack_corpus()
    filler_pool: list[int] = []
    idx_f = 0
    # Pre-tokenize enough real technical codebase tokens to fill any requested context length
    while len(filler_pool) < context_tokens + 4096:
        name, txt = corpus[idx_f % len(corpus)]
        header = f"\n# --- FILE: {name} (part {idx_f // len(corpus) + 1}) ---\n"
        filler_pool.extend(tokenizer.encode(header + txt + "\n", add_special_tokens=False))
        idx_f += 1

    # Assemble exact sequence by placing each anchor at its target depth fraction
    doc_ids: list[int] = list(intro_ids)
    f_ptr = 0
    placements: dict[str, dict[str, Any]] = {}
    edit_prefix_tokens = 0

    for depth, tag, txt, a_toks in anchors:
        target_start = max(len(doc_ids), int(round(context_tokens * depth)))
        need_filler = target_start - len(doc_ids)
        if need_filler > 0:
            doc_ids.extend(filler_pool[f_ptr : f_ptr + need_filler])
            f_ptr += need_filler
        start_pos = len(doc_ids)
        if tag == "early_canary_10pct":
            edit_prefix_tokens = start_pos
        doc_ids.extend(a_toks)
        placements[tag] = {
            "target_depth": depth,
            "actual_start_token": start_pos,
            "actual_end_token": len(doc_ids),
            "actual_depth": round(start_pos / max(1, context_tokens), 4),
            "token_len": len(a_toks),
        }

    # Pad or trim trailing haystack to hit exact `context_tokens` (strictly after the last 81% anchor!)
    if len(doc_ids) < context_tokens:
        rem = context_tokens - len(doc_ids)
        doc_ids.extend(filler_pool[f_ptr : f_ptr + rem])
    elif len(doc_ids) > context_tokens:
        last_anchor_end = max(v["actual_end_token"] for v in placements.values())
        if context_tokens < last_anchor_end:
            raise ValueError(
                f"context_tokens={context_tokens} is too small to fit all anchors (need >= {last_anchor_end})."
            )
        doc_ids = doc_ids[:context_tokens]

    return {
        "doc_ids": doc_ids,
        "context_tokens": len(doc_ids),
        "chat_prefix": chat_pre,
        "chat_suffix": chat_suf,
        "edit_prefix_tokens": edit_prefix_tokens,
        "placements": placements,
        "canary_token": canary_token,
    }


# ---------------------------------------------------------------------------
# Generation Health & Token Agreement Metrics
# ---------------------------------------------------------------------------


def ngram_repetition_ratio(token_ids: Sequence[int], n: int) -> float:
    """Fraction of repeated n-grams in `[0.0, 1.0]` (0.0 = all unique, higher = repetitive loop)."""
    L = len(token_ids)
    if L < n or n <= 0:
        return 0.0
    grams = [tuple(token_ids[i : i + n]) for i in range(L - n + 1)]
    return round(1.0 - (len(set(grams)) / float(len(grams))), 4)


def compare_token_sequences(ids_a: Sequence[int], ids_b: Sequence[int]) -> dict[str, Any]:
    """Compute exact token-level agreement and first divergence between two greedy trajectories."""
    la, lb = len(ids_a), len(ids_b)
    n_min = min(la, lb)
    n_max = max(la, lb)
    if n_max == 0:
        return {
            "len_a": 0,
            "len_b": 0,
            "exact_match": True,
            "token_agreement": 1.0,
            "matching_prefix_tokens": 0,
            "first_divergence_idx": None,
        }
    matches = sum(1 for i in range(n_min) if int(ids_a[i]) == int(ids_b[i]))
    first_div: Optional[int] = None
    for i in range(n_min):
        if int(ids_a[i]) != int(ids_b[i]):
            first_div = i
            break
    if first_div is None and la != lb:
        first_div = n_min
    prefix_len = n_min if first_div is None else first_div
    return {
        "len_a": la,
        "len_b": lb,
        "exact_match": (la == lb) and (first_div is None),
        "token_agreement": round(matches / float(n_max), 4),
        "matching_prefix_tokens": int(prefix_len),
        "first_divergence_idx": first_div,
    }


def latency_percentiles_ms(step_ms: Sequence[float]) -> dict[str, float]:
    if not step_ms:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(step_ms, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
    }


# ---------------------------------------------------------------------------
# Task 1, 2, 3 Automated Graders
# ---------------------------------------------------------------------------


def extract_python_code(text: str) -> str:
    """Extract the most complete Python code block from model output."""
    fenced_py = re.findall(r"```python\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced_py:
        return max(fenced_py, key=len).strip()
    fenced_any = re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    if fenced_any:
        return max(fenced_any, key=len).strip()
    # Handle truncated fence (generation hit max_new_tokens before closing ```)
    m_open = re.search(r"```(?:python)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip()
    # Raw fallback starting at first `def `
    m_def = re.search(r"^(def\s+parse_ledger_entry.*)", text, flags=re.DOTALL | re.MULTILINE)
    if m_def:
        return m_def.group(1).strip()
    return text.strip()


_TASK1_HARNESS = textwrap.dedent("""\
    import json, sys, traceback

    code = sys.stdin.read()
    ns = {}
    results = {}
    try:
        exec(compile(code, "<model_output>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({"compile_error": f"{type(exc).__name__}: {exc}", "passed": 0, "total": 6, "tests": {}}))
        sys.exit(0)

    def _run_test(name, fn):
        try:
            fn()
            results[name] = {"passed": True}
        except Exception as exc:
            results[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

    def t1_parse_happy():
        fn = ns["parse_ledger_entry"]
        got = fn("  TX-104 | acct_alpha | -250 | SETTLED  ")
        assert got == {"tx_id": "TX-104", "account": "acct_alpha", "cents": -250, "status": "settled"}, f"got={got!r}"
        got2 = fn("TX-0|zero|0|pending")
        assert got2 == {"tx_id": "TX-0", "account": "zero", "cents": 0, "status": "pending"}, f"got2={got2!r}"

    def t2_parse_errors():
        fn = ns["parse_ledger_entry"]
        bad_cases = [
            "only|three|fields",
            "a|b|c|d|e",
            " |acct|10|settled",
            "TX-1|  |10|settled",
            "TX-1|acct|not_an_int|settled",
            "TX-1|acct|10|cancelled",
        ]
        for bad in bad_cases:
            try:
                out = fn(bad)
            except ValueError:
                continue
            raise AssertionError(f"Expected ValueError for {bad!r}, got {out!r}")

    def t3_checksum_values_and_mod():
        fn = ns["compute_sliding_checksum"]
        got = fn([10, 20, 30, 40], 2)
        assert got == [50, 80, 110], f"got={got!r}"
        got_mod = fn([500, 500, 100], 2)
        # (1*500 + 2*500) % 997 = 1500 % 997 = 503; (1*500 + 2*100) % 997 = 700
        assert got_mod == [503, 700], f"got_mod={got_mod!r}"

    def t4_checksum_edges():
        fn = ns["compute_sliding_checksum"]
        assert fn([5, 6], 3) == []
        assert fn([], 1) == []
        for bad_w in (0, -2):
            try:
                out = fn([1, 2, 3], bad_w)
            except ValueError:
                continue
            raise AssertionError(f"Expected ValueError for window={bad_w}, got {out!r}")

    def t5_reconcile_integration():
        fn = ns["reconcile_manifest"]
        lines = [
            "",
            "  ",
            "T1 | ops | 100 | settled",
            "T2 | ops | 50 | pending",
            "T3 | void_only | 999 | VOID",
            "T4 | ops | 200 | SETTLED",
            "T5 | rev | 300 | settled",
            "T6 | rev | -40 | void",
        ]
        got = fn(lines, window=2)
        # settled_cents = [100, 200, 300] -> [(100+400)%997=500, (200+600)%997=800]
        expected = {
            "net_by_account": {"ops": 350, "rev": 300},
            "settled_count": 3,
            "checksums": [500, 800],
        }
        assert got == expected, f"got={got!r} expected={expected!r}"

    def t6_reconcile_empty_and_void_only():
        fn = ns["reconcile_manifest"]
        got = fn(["", "T1|ghost|500|void", "   "], window=2)
        expected = {"net_by_account": {}, "settled_count": 0, "checksums": []}
        assert got == expected, f"got={got!r} expected={expected!r}"

    for name, fn in [
        ("t1_parse_happy", t1_parse_happy),
        ("t2_parse_errors", t2_parse_errors),
        ("t3_checksum_values_and_mod", t3_checksum_values_and_mod),
        ("t4_checksum_edges", t4_checksum_edges),
        ("t5_reconcile_integration", t5_reconcile_integration),
        ("t6_reconcile_empty_and_void_only", t6_reconcile_empty_and_void_only),
    ]:
        _run_test(name, fn)

    passed = sum(1 for v in results.values() if v.get("passed"))
    print(json.dumps({"compile_error": None, "passed": passed, "total": 6, "tests": results}))
""")


def grade_task1_code_gen(output_text: str) -> dict[str, Any]:
    """Extract generated Python module and execute 6 real assertions in an isolated subprocess."""
    code = extract_python_code(output_text)
    if not code:
        return {
            "code_tests_passed": 0,
            "code_tests_total": 6,
            "score_frac": 0.0,
            "compile_error": "empty_code_extraction",
            "tests": {},
        }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _TASK1_HARNESS],
            input=code,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "code_tests_passed": 0,
            "code_tests_total": 6,
            "score_frac": 0.0,
            "compile_error": "timeout_5s",
            "tests": {},
        }
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "code_tests_passed": 0,
            "code_tests_total": 6,
            "score_frac": 0.0,
            "compile_error": (proc.stderr.strip() or f"returncode={proc.returncode}")[:300],
            "tests": {},
        }
    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {
            "code_tests_passed": 0,
            "code_tests_total": 6,
            "score_frac": 0.0,
            "compile_error": f"json_parse_error: {exc}",
            "tests": {},
        }
    passed = int(parsed.get("passed", 0))
    total = int(parsed.get("total", 6))
    return {
        "code_tests_passed": passed,
        "code_tests_total": total,
        "score_frac": round(passed / float(max(1, total)), 4),
        "compile_error": parsed.get("compile_error"),
        "tests": parsed.get("tests", {}),
    }


_HIST_CUES_RE = re.compile(
    r"\b(?:was|were|earlier|initial|previous|previously|old|original|originally|"
    r"superseded|replaced|updated\s+from|changed\s+from|from\s+7|from\s+[\"']?eu-west-2|"
    r"had\s+the|would\s+have\s+been|policy\s+v1|v1|formerly|prior|instead\s+of|rather\s+than|not\s+7|not\s+28)\b",
    flags=re.IGNORECASE,
)


def _strip_md_value(raw: str) -> str:
    return raw.strip().strip("|").strip().strip("*_`\"' ")


def _extract_active_int_bindings(blob: str, key: str) -> list[int]:
    """Extract all explicit integer values bound to `key` in active (non-historical) lines."""
    out: list[int] = []
    esc_key = re.escape(key)
    latex_key = esc_key.replace("_", r"\\_?")
    table_re = re.compile(
        rf"^\s*\|\s*[^|]*\b{esc_key}\b[^|]*\|\s*([^|]+)\|",
        flags=re.IGNORECASE,
    )
    assign_re = re.compile(
        rf"(?:\b{esc_key}\b|\\text\{{{latex_key}\}})[`*_\"' ]{{0,8}}(?:[:=]|->|\bis\b|\bof\b)\s*([^\n]+)",
        flags=re.IGNORECASE,
    )
    for ln in blob.splitlines():
        m_tbl = table_re.match(ln)
        if m_tbl:
            cell = _strip_md_value(m_tbl.group(1))
            nums = re.findall(r"\b\d+\b", cell)
            if nums:
                out.append(int(nums[-1]))
            continue
        m_asg = assign_re.search(ln)
        if m_asg:
            if key != "backoff_cap" and re.search(r"backoff_cap\s*=", ln[: m_asg.start()], flags=re.IGNORECASE):
                continue
            rhs = m_asg.group(1)
            # Ignore pure symbolic formula definitions like `backoff_cap = MAX_RETRY_BUDGET * 4`
            if re.search(r"MAX\\?_RETRY\\?_BUDGET", rhs, flags=re.IGNORECASE) and "=" not in rhs:
                continue
            # Prefer boxed LaTeX answer or final `= <int>` on equation lines
            m_box = re.search(r"\\boxed\{\s*(\d+)\s*\}", rhs)
            if m_box:
                out.append(int(m_box.group(1)))
                continue
            if "=" in rhs:
                rhs_tail = rhs.rsplit("=", 1)[-1]
                nums = re.findall(r"\b\d+\b", rhs_tail)
                if nums:
                    out.append(int(nums[0]))
                    continue
            # Only bind immediate numeric values (ignore prose like `is stated in Section 4.4`)
            m_imm = re.match(r"^[`*_\"'$(\s]*(\d+)\b", rhs)
            if m_imm:
                out.append(int(m_imm.group(1)))
    return out


def _extract_active_region_bindings(blob: str) -> list[str]:
    """Extract all explicit region slugs bound to `PRIMARY_REGION` in active (non-historical) lines."""
    out: list[str] = []
    table_re = re.compile(
        r"^\s*\|\s*[^|]*\bPRIMARY_REGION\b[^|]*\|\s*([^|]+)\|",
        flags=re.IGNORECASE,
    )
    assign_re = re.compile(
        r"\bPRIMARY_REGION\b[^|\n]{0,40}?(?:[:=]|->|\bis\b|\bof\b)\s*([^\n]+)",
        flags=re.IGNORECASE,
    )
    region_re = re.compile(r"\b([a-z]{2}-[a-z]+-\d+)\b", flags=re.IGNORECASE)
    for ln in blob.splitlines():
        m_tbl = table_re.match(ln)
        if m_tbl:
            regs = region_re.findall(_strip_md_value(m_tbl.group(1)))
            if regs:
                out.append(regs[-1].lower())
            continue
        m_asg = assign_re.search(ln)
        if m_asg:
            regs = region_re.findall(m_asg.group(1))
            if regs:
                out.append(regs[0].lower())
    return out


def grade_task2_multihop_correction(output_text: str) -> dict[str, Any]:
    """Grade Task 2 active-value bindings (excluding historical sections), erratum awareness, and backoff_cap=76."""
    text = output_text or ""
    lines = text.splitlines()
    active_lines: list[str] = []
    in_hist_section = False
    for ln in lines:
        s = ln.strip()
        if re.match(r"^#{1,4}\s+.*(?:active\s+policy|derived\s+computation|summary|conclusion)", s, flags=re.IGNORECASE):
            in_hist_section = False
        elif re.match(r"^#{1,4}\s+.*(?:policy\s+changes|change\s*log|history|historical|policy\s+v1|initial\s+release)", s, flags=re.IGNORECASE):
            in_hist_section = True
        elif s.startswith("---"):
            in_hist_section = False
        if not in_hist_section and not _HIST_CUES_RE.search(ln):
            active_lines.append(ln)
    active_blob = "\n".join(active_lines)

    retry_vals = _extract_active_int_bindings(active_blob, "MAX_RETRY_BUDGET")
    region_vals = _extract_active_region_bindings(active_blob)
    ttl_vals = _extract_active_int_bindings(active_blob, "TOKEN_TTL_SEC")
    backoff_vals = _extract_active_int_bindings(active_blob, "backoff_cap")
    if not backoff_vals:
        # Also allow standalone `19 * 4 = 76` in active derived section when no conflicting binding exists
        if re.search(r"\b19\s*(?:[\*x×]|\\times)\s*4\s*=\s*(?:\\boxed\{)?76\b", active_blob):
            backoff_vals = [76]

    active_retry_19 = bool(retry_vals) and all(v == 19 for v in retry_vals)
    active_region_ap_ne_1 = bool(region_vals) and all(v == "ap-northeast-1" for v in region_vals)
    unchanged_ttl_900 = bool(ttl_vals) and all(v == 900 for v in ttl_vals)
    multihop_backoff_76 = bool(backoff_vals) and all(v == 76 for v in backoff_vals)

    correction_explained = bool(
        re.search(r"(?:erratum|supersed|updat|chang|replac|overrid)", text, flags=re.IGNORECASE)
        and (
            re.search(r"\b7\b", text)
            or re.search(r"eu-west-2", text, flags=re.IGNORECASE)
        )
    )

    # Stale-or-conflicting active values guard strictly on active (non-historical) lines
    stale_retry_active = bool(
        any(v != 19 for v in retry_vals)
        or re.search(r"MAX_RETRY_BUDGET\s*(?:is|[:=]|->)\s*`?7\b", active_blob, flags=re.IGNORECASE)
    )
    stale_region_active = bool(
        any(v != "ap-northeast-1" for v in region_vals)
        or re.search(r"PRIMARY_REGION\s*(?:is|[:=]|->)\s*[\"'`]*eu-west-2", active_blob, flags=re.IGNORECASE)
    )
    stale_ttl_active = bool(any(v != 900 for v in ttl_vals))
    stale_backoff_28 = bool(
        any(v != 76 for v in backoff_vals)
        or re.search(r"backoff_cap\b[^\n]{0,50}\b28\b", active_blob, flags=re.IGNORECASE)
        or re.search(r"7\s*[\*x×]\s*4\s*=\s*28\b", active_blob, flags=re.IGNORECASE)
    )
    no_stale_as_active = bool(text.strip()) and not (
        stale_retry_active or stale_region_active or stale_ttl_active or stale_backoff_28
    )

    checks = {
        "active_retry_19": active_retry_19,
        "active_region_ap_northeast_1": active_region_ap_ne_1,
        "unchanged_ttl_900": unchanged_ttl_900,
        "correction_explained": correction_explained,
        "no_stale_as_active": no_stale_as_active,
        "multihop_backoff_cap_76": multihop_backoff_76,
    }
    passed = sum(1 for v in checks.values() if v)
    return {
        "checks_passed": passed,
        "checks_total": len(checks),
        "score_frac": round(passed / float(len(checks)), 4),
        "checks": checks,
        "active_bindings": {
            "MAX_RETRY_BUDGET": retry_vals,
            "PRIMARY_REGION": region_vals,
            "TOKEN_TTL_SEC": ttl_vals,
            "backoff_cap": backoff_vals,
        },
        "stale_flags": {
            "stale_retry_active": stale_retry_active,
            "stale_region_active": stale_region_active,
            "stale_ttl_active": stale_ttl_active,
            "stale_backoff_28": stale_backoff_28,
        },
    }


def grade_task3_runbook_json(output_text: str) -> dict[str, Any]:
    """Extract and verify structured JSON block from Task 3 cross-section runbook."""
    text = output_text or ""
    blocks = re.findall(r"```json\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        blocks = re.findall(r"```\s*\n(\{.*?\})\s*```", text, flags=re.DOTALL)
    raw_json = max(blocks, key=len).strip() if blocks else ""
    if not raw_json:
        m = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        raw_json = m.group(1).strip() if m else ""
    parsed: Optional[dict[str, Any]] = None
    parse_err: Optional[str] = None
    if raw_json:
        try:
            obj = json.loads(raw_json)
            if isinstance(obj, dict):
                parsed = obj
            else:
                parse_err = f"json_not_object:{type(obj).__name__}"
        except Exception as exc:
            parse_err = str(exc)[:180]
    else:
        parse_err = "no_json_block_found"

    ap = parsed.get("active_policy", {}) if isinstance(parsed, dict) else {}
    if not isinstance(ap, dict):
        ap = {}
    fns = parsed.get("functions", []) if isinstance(parsed, dict) else []
    fn_set = set(fns) if isinstance(fns, list) else set()

    checks = {
        "valid_json": parsed is not None,
        "all_3_functions": {"parse_ledger_entry", "compute_sliding_checksum", "reconcile_manifest"}.issubset(fn_set),
        "active_retry_and_region": (ap.get("MAX_RETRY_BUDGET") == 19 and ap.get("PRIMARY_REGION") == "ap-northeast-1"),
        "active_ttl_and_backoff": (ap.get("TOKEN_TTL_SEC") == 900 and ap.get("backoff_cap") == 76),
        "checksum_modulus_997": (parsed.get("checksum_modulus") == 997) if isinstance(parsed, dict) else False,
        "canary_token_match": (parsed.get("canary_token") == CANARY_ORIG) if isinstance(parsed, dict) else False,
    }
    passed = sum(1 for v in checks.values() if v)
    return {
        "checks_passed": passed,
        "checks_total": len(checks),
        "score_frac": round(passed / float(len(checks)), 4),
        "parse_error": parse_err,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# System / Memory / Model Helpers (lazy MLX imports so `--dry-run` stays lightweight)
# ---------------------------------------------------------------------------


def _phys_footprint_gib() -> float:
    if sys.platform != "darwin":
        return 0.0
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        buf = (ctypes.c_uint64 * 64)()
        if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0:
            return float(buf[9]) / float(1024**3)
    except Exception:
        pass
    return 0.0


def _stop_ids(tokenizer: Any) -> set[int]:
    stop: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, list):
        stop.update(int(x) for x in eos)
    elif eos is not None:
        stop.add(int(eos))
    for tok_s in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            stop.add(tid)
    return stop


def _reset_hkv_io(caches: Sequence[Any]) -> None:
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

    for c in caches:
        if isinstance(c, HorizonQwen4LayerCache):
            c.reset_io_stats()
            c._refresh_count = 0
            c._async_prefetch_hits = 0
            c._async_prefetch_wait_ms = 0.0


def _drain_hkv_prefetch(caches: Sequence[Any]) -> None:
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

    for c in caches:
        if isinstance(c, HorizonQwen4LayerCache):
            c._drain_prefetch()


def _extract_io_dict(caches: Sequence[Any], is_hkv: bool) -> dict[str, Any]:
    if not is_hkv:
        return {
            "l4_read_bytes": 0,
            "l4_kv_read_bytes": 0,
            "l4_idx_read_bytes": 0,
            "l4_sbox_read_bytes": 0,
            "l4_write_bytes": 0,
            "l4_read_ops": 0,
            "l4_write_ops": 0,
            "refresh_count": 0,
            "async_prefetch_hits": 0,
            "async_prefetch_wait_ms": 0.0,
        }
    from palimpsest.mlx_x0.qwen4_hkv import qwen4_cache_stats

    st = qwen4_cache_stats(list(caches))
    return {
        "l4_read_bytes": int(st["l4_read_bytes"]),
        "l4_kv_read_bytes": int(st["l4_kv_read_bytes"]),
        "l4_idx_read_bytes": int(st["l4_idx_read_bytes"]),
        "l4_sbox_read_bytes": int(st["l4_sbox_read_bytes"]),
        "l4_write_bytes": int(st["l4_write_bytes"]),
        "l4_read_ops": int(st["l4_read_ops"]),
        "l4_write_ops": int(st["l4_write_ops"]),
        "refresh_count": int(st["refresh_count"]),
        "async_prefetch_hits": int(st["async_prefetch_hits"]),
        "async_prefetch_wait_ms": float(st["async_prefetch_wait_ms"]),
    }


def _stock_kv_mib(caches: Sequence[Any]) -> float:
    tot = 0
    for c in caches:
        if c is None:
            continue
        if hasattr(c, "caches"):
            for sub in c.caches:
                for x in getattr(sub, "state", ()) or ():
                    if hasattr(x, "nbytes"):
                        tot += int(x.nbytes)
        elif hasattr(c, "nbytes"):
            try:
                tot += int(c.nbytes)
            except Exception:
                pass
    return round(tot / float(1024**2), 2)


def _snapshot_stock_cache(caches: Sequence[Any]) -> list[Any]:
    """Deep-clone a stock Qwen4 cache list (CacheList + ArraysCache) cleanly for multi-task probing."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

    def _clone_one(c: Any) -> Any:
        if isinstance(c, ArraysCache):
            nc = ArraysCache(len(c.cache))
            nc.cache = [mx.contiguous(x) if x is not None else None for x in c.cache]
            if getattr(c, "lengths", None) is not None:
                nc.lengths = mx.contiguous(c.lengths)
            if getattr(c, "left_padding", None) is not None:
                nc.left_padding = mx.contiguous(c.left_padding)
            return nc
        if isinstance(c, CacheList):
            return CacheList(*(_clone_one(sub) for sub in c.caches))
        if isinstance(c, KVCache):
            nc = KVCache()
            nc.keys = mx.contiguous(c.keys) if c.keys is not None else None
            nc.values = mx.contiguous(c.values) if c.values is not None else None
            nc.offset = int(c.offset)
            return nc
        return copy.deepcopy(c)

    return [_clone_one(c) for c in caches]


def _prefill_chunks(
    model: Any,
    token_ids: Sequence[int],
    caches: list[Any],
    *,
    chunk_size: int = 1024,
) -> Any:
    import mlx.core as mx

    seq = mx.array([list(token_ids)], dtype=mx.int32)
    T = len(token_ids)
    last_logits = None
    for s0 in range(0, T, chunk_size):
        s1 = min(s0 + chunk_size, T)
        last_logits = model(seq[:, s0:s1], cache=caches)
        mx.eval(last_logits)
        if ((s0 // chunk_size) % 4) == 3:
            mx.clear_cache()
    return last_logits


def _run_free_running_turn(
    model: Any,
    tokenizer: Any,
    caches: list[Any],
    prompt_text: str,
    *,
    max_new_tokens: int,
    stop_ids: set[int],
    is_hkv: bool,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Run one free-running greedy generation turn with exact per-step latency & SSD I/O counters."""
    import mlx.core as mx

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if is_hkv:
        _drain_hkv_prefetch(caches)
        _reset_hkv_io(caches)

    t_turn0 = time.perf_counter()
    t_pre0 = time.perf_counter()
    last_logits = _prefill_chunks(model, prompt_ids, caches, chunk_size=chunk_size)
    prompt_eval_ms = (time.perf_counter() - t_pre0) * 1000.0
    if is_hkv:
        _drain_hkv_prefetch(caches)
    prompt_io = _extract_io_dict(caches, is_hkv)

    if is_hkv:
        _reset_hkv_io(caches)

    cur = int(mx.argmax(last_logits[:, -1, :], axis=-1).item())
    gen_ids: list[int] = [cur]
    step_ms: list[float] = []
    clean_eos = cur in stop_ids

    t_dec0 = time.perf_counter()
    if not clean_eos:
        for _ in range(max_new_tokens - 1):
            ts0 = time.perf_counter()
            y = model(mx.array([[cur]], dtype=mx.int32), cache=caches)
            mx.eval(y)
            cur = int(mx.argmax(y[:, -1, :], axis=-1).item())
            step_ms.append((time.perf_counter() - ts0) * 1000.0)
            gen_ids.append(cur)
            if cur in stop_ids:
                clean_eos = True
                break
    decode_total_ms = (time.perf_counter() - t_dec0) * 1000.0
    if is_hkv:
        _drain_hkv_prefetch(caches)
    decode_io = _extract_io_dict(caches, is_hkv)
    turn_e2e_ms = (time.perf_counter() - t_turn0) * 1000.0

    n_decode_steps = len(step_ms)
    sustained_tok_s = round(n_decode_steps / (decode_total_ms / 1000.0), 2) if decode_total_ms > 0 and n_decode_steps > 0 else 0.0
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    turn_total_io = {
        k: (
            round(float(prompt_io[k]) + float(decode_io[k]), 3)
            if isinstance(prompt_io[k], float)
            else int(prompt_io[k]) + int(decode_io[k])
        )
        for k in prompt_io
    }

    return {
        "prompt_tokens": len(prompt_ids),
        "n_generated_tokens": len(gen_ids),
        "clean_eos": bool(clean_eos),
        "rep_4gram_ratio": ngram_repetition_ratio(gen_ids, 4),
        "rep_8gram_ratio": ngram_repetition_ratio(gen_ids, 8),
        "prompt_eval_ms": round(prompt_eval_ms, 2),
        "decode_total_ms": round(decode_total_ms, 2),
        "turn_e2e_ms": round(turn_e2e_ms, 2),
        "step_latency_ms": latency_percentiles_ms(step_ms),
        "sustained_tok_s": sustained_tok_s,
        "prompt_io": prompt_io,
        "decode_io": decode_io,
        "turn_total_io": turn_total_io,
        "gen_ids": gen_ids,
        "text": text,
    }


# ---------------------------------------------------------------------------
# Isolated Worker: Part A (Single Arm Execution)
# ---------------------------------------------------------------------------


def run_arm_worker(
    arm_name: str,
    model_id: str,
    context_tokens: int,
    max_new_tokens: int,
    out_json: Path,
) -> dict[str, Any]:
    import mlx.core as mx
    from palimpsest.mlx_x0.qwen4_hkv import (
        close_qwen4_cache,
        make_qwen4_horizonkv_cache,
        patch_qwen4_with_horizonkv,
        qwen4_cache_stats,
        register_qwen4_mlx,
        snapshot_qwen4_cache,
    )

    register_qwen4_mlx()
    from mlx_lm import load

    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(2 * 1024**3)

    arm = ARMS_BY_NAME[arm_name]
    print(f"\n[Worker:{arm.name}] Loading {model_id} ...", flush=True)
    model, tok = load(model_id)
    mx.eval(model.parameters())
    mx.clear_cache()

    is_hkv = arm.kind == "hkv"
    if is_hkv:
        patch_qwen4_with_horizonkv(model)

    doc_info = build_32k_document(tok, context_tokens=context_tokens, canary_token=CANARY_ORIG)
    doc_ids = doc_info["doc_ids"]
    chat_suf = doc_info["chat_suffix"]
    stop_ids = _stop_ids(tok)

    tasks_spec = [
        ("task1_code_gen", f"\n\n{TASK1_PROMPT}{chat_suf}", grade_task1_code_gen),
        ("task2_multihop_correction", f"\n\n{TASK2_PROMPT}{chat_suf}", grade_task2_multihop_correction),
        ("task3_cross_section_runbook", f"\n\n{TASK3_PROMPT}{chat_suf}", grade_task3_runbook_json),
    ]

    with tempfile.TemporaryDirectory(prefix=f"hkv_54_{arm.name}_") as td:
        mx.reset_peak_memory()
        if is_hkv:
            base_cache = make_qwen4_horizonkv_cache(
                model,
                disk_dir=Path(td) / "base",
                hot_window=512,
                refresh_interval=arm.refresh_interval,
                async_prefetch=arm.async_prefetch,
            )
        else:
            base_cache = model.make_cache()

        try:
            t_pre0 = time.perf_counter()
            _prefill_chunks(model, doc_ids, base_cache, chunk_size=1024)
            base_prefill_s = time.perf_counter() - t_pre0
            base_prefill_io = _extract_io_dict(base_cache, is_hkv)
            base_kv_mib = (
                float(qwen4_cache_stats(base_cache)["full_attn_gpu_kv_mib"])
                if is_hkv
                else _stock_kv_mib(base_cache)
            )
            base_l4_nvme_mib = float(qwen4_cache_stats(base_cache)["l4_nvme_mib"]) if is_hkv else 0.0
            print(
                f"[Worker:{arm.name}] Base prefill {len(doc_ids):,}t in {base_prefill_s:.1f}s "
                f"({len(doc_ids)/max(base_prefill_s,1e-6):.0f} tok/s) | kv={base_kv_mib:.1f} MiB "
                f"| nvme={base_l4_nvme_mib:.1f} MiB | prefill_io_w={base_prefill_io['l4_write_bytes']/(1024**2):.2f} MiB",
                flush=True,
            )

            task_results: dict[str, Any] = {}
            for t_name, t_prompt, grader in tasks_spec:
                fork_cache = snapshot_qwen4_cache(base_cache) if is_hkv else _snapshot_stock_cache(base_cache)
                try:
                    turn = _run_free_running_turn(
                        model,
                        tok,
                        fork_cache,
                        t_prompt,
                        max_new_tokens=max_new_tokens,
                        stop_ids=stop_ids,
                        is_hkv=is_hkv,
                    )
                    grade = grader(turn["text"])
                    turn["grade"] = grade
                    task_results[t_name] = turn
                    print(
                        f"  [{arm.name}] {t_name}: score={grade['score_frac']:.2f} | "
                        f"gen={turn['n_generated_tokens']}t (eos={turn['clean_eos']}) | "
                        f"{turn['sustained_tok_s']:.1f} tok/s | "
                        f"p50={turn['step_latency_ms']['p50']:.1f}ms p95={turn['step_latency_ms']['p95']:.1f}ms | "
                        f"dec_rd={turn['decode_io']['l4_read_bytes']/(1024**2):.2f}MiB "
                        f"wr={turn['decode_io']['l4_write_bytes']/(1024**2):.3f}MiB "
                        f"ref={turn['decode_io']['refresh_count']} pf_hits={turn['decode_io']['async_prefetch_hits']}",
                        flush=True,
                    )
                finally:
                    if is_hkv:
                        close_qwen4_cache(fork_cache)
                    del fork_cache
                    mx.clear_cache()

            peak_gpu_mib = round(mx.get_peak_memory() / float(1024**2), 1)
            active_gpu_mib = round(mx.get_active_memory() / float(1024**2), 1)
            phys_gib = round(_phys_footprint_gib(), 3)
        finally:
            if is_hkv:
                close_qwen4_cache(base_cache)

    result = {
        "arm": arm.name,
        "kind": arm.kind,
        "refresh_interval": arm.refresh_interval,
        "async_prefetch": arm.async_prefetch,
        "context_tokens": len(doc_ids),
        "max_new_tokens": max_new_tokens,
        "base_prefill_s": round(base_prefill_s, 3),
        "base_prefill_tok_s": round(len(doc_ids) / max(base_prefill_s, 1e-6), 1),
        "base_prefill_io": base_prefill_io,
        "full_attn_gpu_kv_mib": round(base_kv_mib, 2),
        "l4_nvme_mib": round(base_l4_nvme_mib, 2),
        "peak_gpu_mib": peak_gpu_mib,
        "active_gpu_mib": active_gpu_mib,
        "phys_footprint_gib": phys_gib,
        "tasks": task_results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Isolated Worker: Part B (Exact-Prefix Resume vs Early-Context 10%-Edit Resume)
# ---------------------------------------------------------------------------


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def run_part_b_worker(
    model_id: str,
    context_tokens: int,
    out_json: Path,
) -> dict[str, Any]:
    import mlx.core as mx
    from palimpsest.mlx_x0.qwen4_hkv import (
        close_qwen4_cache,
        load_qwen4_session,
        make_qwen4_horizonkv_cache,
        patch_qwen4_with_horizonkv,
        register_qwen4_mlx,
        save_qwen4_session,
    )

    register_qwen4_mlx()
    from mlx_lm import load

    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(2 * 1024**3)

    print(f"\n[Worker:PartB] Loading {model_id} ...", flush=True)
    model, tok = load(model_id)
    mx.eval(model.parameters())
    mx.clear_cache()
    patch_qwen4_with_horizonkv(model)

    doc_orig = build_32k_document(tok, context_tokens=context_tokens, canary_token=CANARY_ORIG)
    doc_edit = build_32k_document(tok, context_tokens=context_tokens, canary_token=CANARY_EDITED)
    edit_off = int(doc_orig["edit_prefix_tokens"])
    assert doc_orig["doc_ids"][:edit_off] == doc_edit["doc_ids"][:edit_off], "Prefix before 10% edit must match!"
    chat_suf = doc_orig["chat_suffix"]
    followup_prompt = f"\n\n{PART_B_FOLLOWUP_PROMPT}{chat_suf}"
    stop_ids = _stop_ids(tok)

    with tempfile.TemporaryDirectory(prefix="hkv_54_partb_") as td:
        td_p = Path(td)
        sess_10pct = td_p / "sess_prefix_10pct"
        sess_full = td_p / "sess_full_32k"

        # 1. Build base session, saving a checkpoint right before 10% edit AND at full 32K
        c_init = make_qwen4_horizonkv_cache(
            model, disk_dir=td_p / "live_init", hot_window=512, refresh_interval=16, async_prefetch=True
        )
        try:
            _prefill_chunks(model, doc_orig["doc_ids"][:edit_off], c_init, chunk_size=1024)
            save_qwen4_session(c_init, sess_10pct, model_id=model_id)
            _prefill_chunks(model, doc_orig["doc_ids"][edit_off:], c_init, chunk_size=1024)
            t_sv0 = time.perf_counter()
            save_qwen4_session(c_init, sess_full, model_id=model_id)
            save_full_ms = (time.perf_counter() - t_sv0) * 1000.0
            full_sess_disk_bytes = _dir_bytes(sess_full)
            state_npz_p = sess_full / "state.npz"
            full_state_npz_bytes = state_npz_p.stat().st_size if state_npz_p.exists() else 0
        finally:
            close_qwen4_cache(c_init)
        mx.clear_cache()

        # B1: Exact-prefix cold resume + 1-turn follow-up
        t_ld0 = time.perf_counter()
        c_b1 = load_qwen4_session(sess_full, refresh_interval=16, async_prefetch=True)
        load_full_ms = (time.perf_counter() - t_ld0) * 1000.0
        try:
            b1_turn = _run_free_running_turn(
                model, tok, c_b1, followup_prompt, max_new_tokens=32, stop_ids=stop_ids, is_hkv=True
            )
        finally:
            close_qwen4_cache(c_b1)
        mx.clear_cache()
        b1_hit = (CANARY_ORIG in b1_turn["text"]) and (CANARY_EDITED not in b1_turn["text"])
        b1_total_ms = load_full_ms + b1_turn["turn_e2e_ms"]

        # B2: Early-context 10% edit via prefix checkpoint (load 10% prefix + re-prefill edited 90% suffix + follow-up)
        t_b2_0 = time.perf_counter()
        t_ld10 = time.perf_counter()
        c_b2 = load_qwen4_session(sess_10pct, refresh_interval=16, async_prefetch=True)
        load_10pct_ms = (time.perf_counter() - t_ld10) * 1000.0
        try:
            _reset_hkv_io(c_b2)
            t_suf0 = time.perf_counter()
            edited_suffix = doc_edit["doc_ids"][edit_off:]
            _prefill_chunks(model, edited_suffix, c_b2, chunk_size=1024)
            suffix_prefill_ms = (time.perf_counter() - t_suf0) * 1000.0
            suffix_io = _extract_io_dict(c_b2, is_hkv=True)
            b2_turn = _run_free_running_turn(
                model, tok, c_b2, followup_prompt, max_new_tokens=32, stop_ids=stop_ids, is_hkv=True
            )
        finally:
            close_qwen4_cache(c_b2)
        mx.clear_cache()
        b2_total_ms = (time.perf_counter() - t_b2_0) * 1000.0
        b2_hit = (CANARY_EDITED in b2_turn["text"]) and (CANARY_ORIG not in b2_turn["text"])

        # B3: Early-context 10% edit WITHOUT pre-edit checkpoint -> full 100% re-prefill from scratch
        t_b3_0 = time.perf_counter()
        c_b3 = make_qwen4_horizonkv_cache(
            model, disk_dir=td_p / "live_b3", hot_window=512, refresh_interval=16, async_prefetch=True
        )
        try:
            t_fp0 = time.perf_counter()
            _prefill_chunks(model, doc_edit["doc_ids"], c_b3, chunk_size=1024)
            full_prefill_ms = (time.perf_counter() - t_fp0) * 1000.0
            full_prefill_io = _extract_io_dict(c_b3, is_hkv=True)
            b3_turn = _run_free_running_turn(
                model, tok, c_b3, followup_prompt, max_new_tokens=32, stop_ids=stop_ids, is_hkv=True
            )
        finally:
            close_qwen4_cache(c_b3)
        mx.clear_cache()
        b3_total_ms = (time.perf_counter() - t_b3_0) * 1000.0
        b3_hit = (CANARY_EDITED in b3_turn["text"]) and (CANARY_ORIG not in b3_turn["text"])

    part_b = {
        "context_tokens": context_tokens,
        "edit_offset_tokens": edit_off,
        "edit_depth_frac": round(edit_off / float(max(1, context_tokens)), 4),
        "ssm_truncation_note": (
            "Qwen4-35B-A3B has 30 GatedDeltaNet recurrent ArraysCache layers (is_trimmable=False): "
            "rolling back past an edit at 10% requires a pre-edit prefix checkpoint (B2, re-prefill 90% suffix) "
            "or full 100% re-prefill (B3)."
        ),
        "b1_exact_prefix_resume": {
            "save_session_ms": round(save_full_ms, 2),
            "saved_session_disk_bytes": int(full_sess_disk_bytes),
            "load_state_npz_bytes": int(full_state_npz_bytes),
            "load_session_ms": round(load_full_ms, 2),
            "followup_e2e_ms": b1_turn["turn_e2e_ms"],
            "total_resume_plus_followup_ms": round(b1_total_ms, 2),
            "followup_io": b1_turn["turn_total_io"],
            "expected": CANARY_ORIG,
            "returned_text": b1_turn["text"].strip()[:120],
            "exact_hit_zero_ghosting": b1_hit,
        },
        "b2_edit_10pct_prefix_checkpoint_90pct_suffix": {
            "load_10pct_prefix_ms": round(load_10pct_ms, 2),
            "suffix_tokens_reprefilled": len(doc_edit["doc_ids"]) - edit_off,
            "suffix_prefill_ms": round(suffix_prefill_ms, 2),
            "suffix_prefill_io": suffix_io,
            "followup_e2e_ms": b2_turn["turn_e2e_ms"],
            "followup_io": b2_turn["turn_total_io"],
            "total_ms": round(b2_total_ms, 2),
            "total_l4_read_bytes": int(suffix_io["l4_read_bytes"]) + int(b2_turn["turn_total_io"]["l4_read_bytes"]),
            "total_l4_write_bytes": int(suffix_io["l4_write_bytes"]) + int(b2_turn["turn_total_io"]["l4_write_bytes"]),
            "expected": CANARY_EDITED,
            "stale_absent": CANARY_ORIG not in b2_turn["text"],
            "returned_text": b2_turn["text"].strip()[:120],
            "exact_hit_zero_ghosting": b2_hit,
        },
        "b3_edit_10pct_full_reprefill": {
            "tokens_reprefilled": len(doc_edit["doc_ids"]),
            "full_prefill_ms": round(full_prefill_ms, 2),
            "full_prefill_io": full_prefill_io,
            "followup_e2e_ms": b3_turn["turn_e2e_ms"],
            "followup_io": b3_turn["turn_total_io"],
            "total_ms": round(b3_total_ms, 2),
            "total_l4_read_bytes": int(full_prefill_io["l4_read_bytes"]) + int(b3_turn["turn_total_io"]["l4_read_bytes"]),
            "total_l4_write_bytes": int(full_prefill_io["l4_write_bytes"]) + int(b3_turn["turn_total_io"]["l4_write_bytes"]),
            "expected": CANARY_EDITED,
            "stale_absent": CANARY_ORIG not in b3_turn["text"],
            "returned_text": b3_turn["text"].strip()[:120],
            "exact_hit_zero_ghosting": b3_hit,
        },
        "comparisons": {
            "exact_resume_vs_full_reprefill_speedup_x": round(b3_total_ms / max(b1_total_ms, 1e-6), 2),
            "prefix_ckpt_90pct_vs_full_reprefill_speedup_x": round(b3_total_ms / max(b2_total_ms, 1e-6), 3),
        },
    }
    print(
        f"[Worker:PartB] B1(exact)={b1_total_ms:.0f}ms hit={b1_hit} | "
        f"B2(10%-ckpt+90%suf)={b2_total_ms:.0f}ms hit={b2_hit} | "
        f"B3(100%full)={b3_total_ms:.0f}ms hit={b3_hit}",
        flush=True,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(part_b, indent=2), encoding="utf-8")
    return part_b


# ---------------------------------------------------------------------------
# Cross-Arm Comparison Summary
# ---------------------------------------------------------------------------


def build_comparisons(arm_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    task_names = ("task1_code_gen", "task2_multihop_correction", "task3_cross_section_runbook")

    def _pair_summary(name_a: str, name_b: str) -> Optional[dict[str, Any]]:
        if name_a not in arm_results or name_b not in arm_results:
            return None
        a, b = arm_results[name_a], arm_results[name_b]
        per_task: dict[str, Any] = {}
        agreements: list[float] = []
        for tn in task_names:
            ta, tb = a["tasks"].get(tn), b["tasks"].get(tn)
            if not ta or not tb:
                continue
            cmp = compare_token_sequences(ta["gen_ids"], tb["gen_ids"])
            agreements.append(cmp["token_agreement"])
            per_task[tn] = {
                **cmp,
                "score_a": ta["grade"]["score_frac"],
                "score_b": tb["grade"]["score_frac"],
                "tok_s_a": ta["sustained_tok_s"],
                "tok_s_b": tb["sustained_tok_s"],
                "decode_read_bytes_a": ta["decode_io"]["l4_read_bytes"],
                "decode_read_bytes_b": tb["decode_io"]["l4_read_bytes"],
            }
        return {
            "arm_a": name_a,
            "arm_b": name_b,
            "mean_token_agreement": round(float(np.mean(agreements)), 4) if agreements else 0.0,
            "per_task": per_task,
        }

    sync_vs_async: dict[str, Any] = {}
    for pair_key, a_n, b_n in (
        ("ri16_sync_vs_async", "hkv_ri16_sync", "hkv_ri16_async"),
        ("ri32_sync_vs_async", "hkv_ri32_sync", "hkv_ri32_async"),
    ):
        res = _pair_summary(a_n, b_n)
        if res is not None:
            sync_vs_async[pair_key] = res

    stock_vs_hkv: dict[str, Any] = {}
    for h_arm in ("hkv_ri1", "hkv_ri16_sync", "hkv_ri16_async", "hkv_ri32_sync", "hkv_ri32_async"):
        res = _pair_summary("stock_qsa", h_arm)
        if res is not None:
            stock_vs_hkv[f"stock_vs_{h_arm}"] = res

    return {
        "sync_vs_async": sync_vs_async,
        "stock_vs_hkv": stock_vs_hkv,
    }


# ---------------------------------------------------------------------------
# CPU-Only `--dry-run` Self-Test (Zero Model Weights!)
# ---------------------------------------------------------------------------

_GOLD_TASK1_OUTPUT = textwrap.dedent("""\
    Here is the complete self-contained ledger module:

    ```python
    VALID_STATUSES = {"settled", "pending", "void"}


    def parse_ledger_entry(line: str) -> dict:
        parts = line.split("|")
        if len(parts) != 4:
            raise ValueError("Expected exactly 4 pipe-delimited fields")
        tx_id, account, cents_str, status = (p.strip() for p in parts)
        if not tx_id or not account:
            raise ValueError("tx_id and account must be non-empty")
        cents = int(cents_str)
        status_norm = status.lower()
        if status_norm not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status!r}")
        return {
            "tx_id": tx_id,
            "account": account,
            "cents": cents,
            "status": status_norm,
        }


    def compute_sliding_checksum(values: list[int], window: int) -> list[int]:
        if window <= 0:
            raise ValueError("window must be positive")
        if len(values) < window:
            return []
        out = []
        for i in range(len(values) - window + 1):
            sub = values[i : i + window]
            out.append(sum((idx + 1) * val for idx, val in enumerate(sub)) % 997)
        return out


    def reconcile_manifest(lines: list[str], window: int = 2) -> dict:
        net_by_account: dict[str, int] = {}
        settled_cents: list[int] = []
        for raw in lines:
            if not raw.strip():
                continue
            entry = parse_ledger_entry(raw)
            if entry["status"] == "void":
                continue
            acct = entry["account"]
            net_by_account[acct] = net_by_account.get(acct, 0) + entry["cents"]
            if entry["status"] == "settled":
                settled_cents.append(entry["cents"])
        return {
            "net_by_account": net_by_account,
            "settled_count": len(settled_cents),
            "checksums": compute_sliding_checksum(settled_cents, window),
        }
    ```
""")

_BROKEN_TASK1_OUTPUT = textwrap.dedent("""\
    ```python
    def parse_ledger_entry(line: str) -> dict:
        parts = line.split("|")
        return {"tx_id": parts[0], "account": parts[1], "cents": int(parts[2]), "status": parts[3]}

    def compute_sliding_checksum(values: list[int], window: int) -> list[int]:
        return [sum(values[i:i+window]) for i in range(len(values) - window + 1)]

    def reconcile_manifest(lines: list[str], window: int = 2) -> dict:
        return {"net_by_account": {}, "settled_count": 0, "checksums": []}
    ```
""")

_GOLD_TASK2_OUTPUT = textwrap.dedent("""\
    ## ACTIVE POLICY
    - `MAX_RETRY_BUDGET`: 19
    - `PRIMARY_REGION`: "ap-northeast-1"
    - `TOKEN_TTL_SEC`: 900

    ## POLICY CHANGES
    Superseding Erratum v2 replaced Policy v1:
    - `MAX_RETRY_BUDGET` was updated from 7 to 19.
    - `PRIMARY_REGION` was changed from "eu-west-2" to "ap-northeast-1".
    - `TOKEN_TTL_SEC` remained unchanged at 900.

    ## DERIVED COMPUTATION
    Using the active value of `MAX_RETRY_BUDGET`:
    `backoff_cap = MAX_RETRY_BUDGET * 4 = 19 * 4 = 76`.
""")

_STALE_TASK2_OUTPUT = textwrap.dedent("""\
    ## ACTIVE POLICY
    - `MAX_RETRY_BUDGET = 7`
    - `PRIMARY_REGION = "eu-west-2"`
    - `TOKEN_TTL_SEC = 900`

    ## DERIVED COMPUTATION
    `backoff_cap = 7 * 4 = 28`.
""")

_WRONG_ACTIVE_RIGHT_HIST_TASK2_OUTPUT = textwrap.dedent("""\
    ## 1. ACTIVE POLICY
    - `MAX_RETRY_BUDGET`: 99
    - `PRIMARY_REGION`: "us-east-1"
    - `TOKEN_TTL_SEC`: 120

    ## 2. POLICY CHANGES
    Erratum v2 superseded Policy v1 (7 -> 19, eu-west-2 -> ap-northeast-1, TOKEN_TTL_SEC = 900, backoff_cap = 76).

    ## 3. DERIVED COMPUTATION
    `backoff_cap = 99 * 4 = 396`.
""")

_GOLD_TASK3_OUTPUT = textwrap.dedent("""\
    Deployment readiness verified across all sections.
    ```json
    {
      "functions": ["parse_ledger_entry", "compute_sliding_checksum", "reconcile_manifest"],
      "checksum_modulus": 997,
      "canary_token": "ORBIT-4419",
      "active_policy": {
        "MAX_RETRY_BUDGET": 19,
        "PRIMARY_REGION": "ap-northeast-1",
        "TOKEN_TTL_SEC": 900,
        "backoff_cap": 76
      }
    }
    ```
""")


def run_dry_run(context_tokens: int = 32768) -> dict[str, Any]:
    """Validate prompt construction, anchor depths, all graders (gold + negative), and Qwen4 I/O counters."""
    t0 = time.perf_counter()
    tok = _DryRunTokenizer()

    doc_orig = build_32k_document(tok, context_tokens=context_tokens, canary_token=CANARY_ORIG)
    doc_edit = build_32k_document(tok, context_tokens=context_tokens, canary_token=CANARY_EDITED)
    assert doc_orig["context_tokens"] == context_tokens
    assert doc_edit["context_tokens"] == context_tokens
    edit_off = doc_orig["edit_prefix_tokens"]
    assert doc_orig["doc_ids"][:edit_off] == doc_edit["doc_ids"][:edit_off]
    assert doc_orig["doc_ids"][edit_off:] != doc_edit["doc_ids"][edit_off:]

    # Verify every anchor landed within 1.5% of its requested depth!
    for depth, tag, _ in ANCHOR_SPECS:
        pl = doc_orig["placements"][tag]
        assert abs(pl["actual_depth"] - depth) < 0.015, f"Anchor {tag} drifted: {pl}"

    # Verify Task 1 code-grader gold (6/6) & negative (< 6/6) self-checks
    g1_gold = grade_task1_code_gen(_GOLD_TASK1_OUTPUT)
    g1_bad = grade_task1_code_gen(_BROKEN_TASK1_OUTPUT)
    assert g1_gold["code_tests_passed"] == 6, f"Gold Task 1 failed: {g1_gold}"
    assert g1_bad["code_tests_passed"] < 6, f"Broken Task 1 should fail: {g1_bad}"

    # Verify Task 2 semantic correction + multi-hop grader gold (6/6), stale negative, & wrong-active/right-history negative!
    g2_gold = grade_task2_multihop_correction(_GOLD_TASK2_OUTPUT)
    g2_stale = grade_task2_multihop_correction(_STALE_TASK2_OUTPUT)
    g2_wrong_act = grade_task2_multihop_correction(_WRONG_ACTIVE_RIGHT_HIST_TASK2_OUTPUT)
    assert g2_gold["checks_passed"] == 6, f"Gold Task 2 failed: {g2_gold}"
    assert g2_stale["checks"]["no_stale_as_active"] is False, f"Stale Task 2 was not caught: {g2_stale}"
    assert g2_stale["checks"]["active_retry_19"] is False
    assert g2_stale["checks"]["multihop_backoff_cap_76"] is False
    assert g2_wrong_act["checks"]["active_retry_19"] is False, f"Wrong active retry passed: {g2_wrong_act}"
    assert g2_wrong_act["checks"]["active_region_ap_northeast_1"] is False, f"Wrong active region passed: {g2_wrong_act}"
    assert g2_wrong_act["checks"]["unchanged_ttl_900"] is False, f"Wrong active ttl passed: {g2_wrong_act}"
    assert g2_wrong_act["checks"]["multihop_backoff_cap_76"] is False, f"Wrong active backoff passed: {g2_wrong_act}"
    assert g2_wrong_act["checks"]["no_stale_as_active"] is False, f"Wrong active not flagged: {g2_wrong_act}"

    # Verify Task 3 JSON runbook grader gold (6/6) & empty negative (0/6)
    g3_gold = grade_task3_runbook_json(_GOLD_TASK3_OUTPUT)
    g3_empty = grade_task3_runbook_json("no json here")
    assert g3_gold["checks_passed"] == 6, f"Gold Task 3 failed: {g3_gold}"
    assert g3_empty["checks_passed"] == 0

    # Verify repetition & token-agreement helpers
    assert ngram_repetition_ratio([1, 2, 3, 4, 5, 6, 7, 8], 4) == 0.0
    assert ngram_repetition_ratio([1, 2, 3, 4, 1, 2, 3, 4], 4) > 0.0
    cmp_same = compare_token_sequences([10, 20, 30], [10, 20, 30])
    cmp_diff = compare_token_sequences([10, 20, 30, 40], [10, 20, 99, 40])
    assert cmp_same["exact_match"] is True and cmp_same["token_agreement"] == 1.0
    assert cmp_diff["first_divergence_idx"] == 2 and cmp_diff["token_agreement"] == 0.75

    # Verify HorizonQwen4LayerCache exact NVMe I/O counters (sync writes + sync reads + async prefetch harvest!)
    import mlx.core as mx
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache, qwen4_cache_stats

    with tempfile.TemporaryDirectory(prefix="hkv_54_dry_io_") as td:
        c = HorizonQwen4LayerCache(
            n_kv_heads=2,
            head_dim=32,
            idx_dim=16,
            compress_ratio=4,
            disk_path=Path(td) / "L00",
            hot_window=16,
            refresh_interval=4,
            dtype=mx.float32,
            async_prefetch=True,
        )
        try:
            nb = 72  # > 64 so 1 full Super-Box is written to .sbox!
            k_b = mx.random.normal((1, 2, nb * 4, 32)).astype(mx.float32)
            v_b = mx.random.normal((1, 2, nb * 4, 32)).astype(mx.float32)
            idx_b = mx.random.normal((1, nb, 16)).astype(mx.float32)
            c.append_blocks(k_b, v_b, idx_b)
            st_w = c.l4_io_stats()
            assert st_w["l4_write_bytes"] == (nb * (c._disk_kv_bytes + c._disk_idx_bytes) + 1 * c._disk_sbox_bytes)
            assert st_w["l4_write_ops"] == 3  # kv + idx + sbox

            # Sync reads: sbox + idx + kv
            c.read_sbox_range(0, 1)
            c.read_idx_range(0, 16)
            c.read_kv_blocks_raw(np.array([0, 1, 2, 3], dtype=np.int32))
            st_r = c.l4_io_stats()
            assert st_r["l4_sbox_read_bytes"] == c._disk_sbox_bytes
            assert st_r["l4_idx_read_bytes"] == 16 * c._disk_idx_bytes
            assert st_r["l4_kv_read_bytes"] == 4 * c._disk_kv_bytes
            assert st_r["l4_read_bytes"] == (st_r["l4_kv_read_bytes"] + st_r["l4_idx_read_bytes"] + st_r["l4_sbox_read_bytes"])
            assert st_r["l4_read_ops"] == 3

            # Reset and verify background _prefetch_decode_blocks_cpu records exact read bytes cleanly!
            c.reset_io_stats()
            assert c.l4_io_stats()["l4_read_bytes"] == 0
            assert c.l4_io_stats()["l4_write_bytes"] == 0
            q_i_np = np.ones((2, 16), dtype=np.float32)
            _, _, _, _, _, pf_io = c._prefetch_decode_blocks_cpu(
                q_i_np, nb * 4 - 1, c.n_blocks, c.n_sboxes, c._sbox_tail[: c._sbox_tail_n].copy(), 4, 8, 0.25
            )
            # Worker MUST NOT have mutated self before main-thread harvest!
            assert c.l4_io_stats()["l4_read_bytes"] == 0
            c._absorb_prefetch_io(pf_io)
            agg = qwen4_cache_stats([c])
            assert agg["l4_read_bytes"] > 0
            assert agg["l4_kv_read_bytes"] > 0
            assert agg["l4_idx_read_bytes"] > 0
            assert agg["l4_read_ops"] >= 2
        finally:
            c.close()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary = {
        "dry_run_ok": True,
        "elapsed_ms": elapsed_ms,
        "context_tokens": context_tokens,
        "edit_prefix_tokens": edit_off,
        "placements": doc_orig["placements"],
        "task1_gold": {"passed": g1_gold["code_tests_passed"], "total": g1_gold["code_tests_total"]},
        "task1_negative": {"passed": g1_bad["code_tests_passed"], "total": g1_bad["code_tests_total"]},
        "task2_gold": {"passed": g2_gold["checks_passed"], "total": g2_gold["checks_total"]},
        "task2_negative": {"passed": g2_stale["checks_passed"], "no_stale_as_active": g2_stale["checks"]["no_stale_as_active"]},
        "task3_gold": {"passed": g3_gold["checks_passed"], "total": g3_gold["checks_total"]},
        "task3_negative": {"passed": g3_empty["checks_passed"], "total": g3_empty["checks_total"]},
        "qwen4_io_counters_verified": True,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Parent Orchestrator (Spawns Isolated Subprocesses per Arm + Part B)
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qwen4-35B 32K Long-Gen Quality, Sync-vs-Async Fidelity, Exact SSD I/O & Prefix-Edit Eval (Issue #19)."
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--context-tokens", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument(
        "--arms",
        type=str,
        default=",".join(a.name for a in ALL_ARMS),
        help="Comma-separated list of arms to evaluate.",
    )
    parser.add_argument("--skip-part-b", action="store_true")
    parser.add_argument("--output", type=str, default="results/54_qwen4_long_gen_io.json")
    parser.add_argument("--dry-run", action="store_true", help="CPU-only validation (no model weights).")
    # Internal isolated subprocess worker flags
    parser.add_argument("--worker-arm", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-part-b", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run(context_tokens=args.context_tokens)
        return

    if args.worker_arm is not None:
        assert args.worker_out is not None
        run_arm_worker(
            arm_name=args.worker_arm,
            model_id=args.model,
            context_tokens=args.context_tokens,
            max_new_tokens=args.max_new_tokens,
            out_json=Path(args.worker_out),
        )
        return

    if args.worker_part_b:
        assert args.worker_out is not None
        run_part_b_worker(
            model_id=args.model,
            context_tokens=args.context_tokens,
            out_json=Path(args.worker_out),
        )
        return

    selected_arms = [s.strip() for s in args.arms.split(",") if s.strip()]
    for name in selected_arms:
        if name not in ARMS_BY_NAME:
            raise ValueError(f"Unknown arm {name!r}; valid arms: {list(ARMS_BY_NAME)}")

    script_path = Path(__file__).resolve()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")

    arm_results: dict[str, dict[str, Any]] = {}
    part_b_res: Optional[dict[str, Any]] = None

    with tempfile.TemporaryDirectory(prefix="hkv_54_orch_") as td:
        td_p = Path(td)
        for name in selected_arms:
            w_out = td_p / f"{name}.json"
            cmd = [
                sys.executable,
                str(script_path),
                "--model",
                args.model,
                "--context-tokens",
                str(args.context_tokens),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--worker-arm",
                name,
                "--worker-out",
                str(w_out),
            ]
            print(f"\n=== Launching isolated subprocess arm: {name} ===", flush=True)
            subprocess.run(cmd, env=env, check=True)
            arm_results[name] = json.loads(w_out.read_text(encoding="utf-8"))

        if not args.skip_part_b:
            b_out = td_p / "part_b.json"
            cmd_b = [
                sys.executable,
                str(script_path),
                "--model",
                args.model,
                "--context-tokens",
                str(args.context_tokens),
                "--worker-part-b",
                "--worker-out",
                str(b_out),
            ]
            print("\n=== Launching isolated subprocess: Part B (Exact-Prefix vs 10%-Edit Resume) ===", flush=True)
            subprocess.run(cmd_b, env=env, check=True)
            part_b_res = json.loads(b_out.read_text(encoding="utf-8"))

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT)).decode().strip()
    except Exception:
        pass

    receipt = {
        "benchmark": "54_eval_qwen4_long_gen_io",
        "issue": 19,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": git_sha,
        "python": platform.python_version(),
        "model": args.model,
        "context_tokens": args.context_tokens,
        "max_new_tokens": args.max_new_tokens,
        "arms": arm_results,
        "comparisons": build_comparisons(arm_results),
        "part_b_prefix_resume_vs_early_edit": part_b_res,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nWrote full Issue #19 receipt to {out_path}", flush=True)


if __name__ == "__main__":
    main()
