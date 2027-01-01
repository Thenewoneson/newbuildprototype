"""Live Qwen4-35B-A3B AES-256-GCM AEAD Overhead & Security Verification Benchmark.

Measures real end-to-end Apple Silicon MLX overhead of `encrypt_l4=True` vs plaintext NVMe L4
across interleaved repeated pairs (`plain_r -> enc_r`) with thermal settle on the exact same
WikiText + planted needle prompt + 128-token staggered async decode (`ri=16`, 80 live NVMe
refreshes). At `--tokens 131072` (`n_sboxes = 512 > 400`), exercises ALL three encrypted disk
tiers live (`.kv`, 16 KiB `.idx_page`, and Level-2 `.sbox` Super-Box scan), and verifies:
  1. Full 128/128 bit-identical decode tokens (plaintext vs encrypted, SHA-256 + mismatch count).
  2. Paired prefill and sustained async-decode overhead (mean, std, and per-round delta).
  3. Encrypted `save_qwen4_session` + `load_qwen4_session` cold resume parity + `require_encryption`.
  4. Fail-closed 1-bit tamper rejection across `.kv`, `.idx` page, `.sbox`, `state.npz.enc`, and `meta.json`.
  5. True ephemeral-key instant crypto-shredding on `close_qwen4_cache()` (and fail-closed ephemeral save).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import platform
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import numpy as np

from horizonkv.crypto import L4IntegrityError, generate_l4_key
from palimpsest.mlx_x0.qwen4_hkv import (
    HorizonQwen4LayerCache,
    close_qwen4_cache,
    load_qwen4_session,
    make_qwen4_horizonkv_cache,
    patch_qwen4_with_horizonkv,
    qwen4_cache_stats,
    register_qwen4_mlx,
    save_qwen4_session,
    snapshot_qwen4_cache,
)

register_qwen4_mlx()
from mlx_lm import load  # noqa: E402
from palimpsest.data_mix import wikitext_documents  # noqa: E402


def _phys_footprint_gib() -> float:
    if sys.platform != "darwin":
        return 0.0
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

        class _RUsageV4(ctypes.Structure):
            _fields_ = [
                ("ri_uuid", ctypes.c_uint8 * 16),
                ("ri_user_time", ctypes.c_uint64),
                ("ri_system_time", ctypes.c_uint64),
                ("ri_pkg_idle_wkups", ctypes.c_uint64),
                ("ri_interrupt_wkups", ctypes.c_uint64),
                ("ri_pageins", ctypes.c_uint64),
                ("ri_wired_size", ctypes.c_uint64),
                ("ri_resident_size", ctypes.c_uint64),
                ("ri_phys_footprint", ctypes.c_uint64),
                ("ri_proc_start_abstime", ctypes.c_uint64),
                ("ri_proc_exit_abstime", ctypes.c_uint64),
                ("ri_child_user_time", ctypes.c_uint64),
                ("ri_child_system_time", ctypes.c_uint64),
                ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
                ("ri_child_interrupt_wkups", ctypes.c_uint64),
                ("ri_child_pageins", ctypes.c_uint64),
                ("ri_child_elapsed_abstime", ctypes.c_uint64),
                ("ri_diskio_bytesread", ctypes.c_uint64),
                ("ri_diskio_byteswritten", ctypes.c_uint64),
                ("ri_cpu_time_qos_default", ctypes.c_uint64),
                ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
                ("ri_cpu_time_qos_background", ctypes.c_uint64),
                ("ri_cpu_time_qos_utility", ctypes.c_uint64),
                ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
                ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
                ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
                ("ri_billed_system_time", ctypes.c_uint64),
                ("ri_serviced_system_time", ctypes.c_uint64),
                ("ri_logical_writes", ctypes.c_uint64),
                ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
                ("ri_instructions", ctypes.c_uint64),
                ("ri_cycles", ctypes.c_uint64),
                ("ri_billed_energy", ctypes.c_uint64),
                ("ri_serviced_energy", ctypes.c_uint64),
                ("ri_interval_max_phys_footprint", ctypes.c_uint64),
                ("ri_runnable_time", ctypes.c_uint64),
            ]

        info = _RUsageV4()
        rc = libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info))
        if rc == 0:
            return float(info.ri_phys_footprint) / float(1024**3)
    except Exception:
        pass
    return 0.0


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stop_ids(tok) -> set[int]:
    s: set[int] = set()
    if getattr(tok, "eos_token_id", None) is not None:
        eid = tok.eos_token_id
        s.update(eid if isinstance(eid, (list, tuple, set)) else [eid])
    if getattr(tok, "eos_token_ids", None):
        s.update(tok.eos_token_ids)
    return s


def _run_arm(
    model,
    tok,
    chunks: list[list[int]],
    needle_key: str,
    needle_val: str,
    *,
    encrypt_l4: bool,
    encryption_key: bytearray | None,
    n_gen: int,
    refresh_interval: int,
    stop_ids: set[int],
    run_security_checks: bool,
    oom_guard_gib: float = 65.0,
) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"hkv_crypto_{'enc' if encrypt_l4 else 'plain'}_") as td:
        mx.reset_peak_memory()
        caches = make_qwen4_horizonkv_cache(
            model,
            disk_dir=Path(td) / "live",
            hot_window=512,
            refresh_interval=refresh_interval,
            async_prefetch=True,
            encrypt_l4=encrypt_l4,
            encryption_key=encryption_key,
        )
        t_pre0 = time.perf_counter()
        total_toks = 0
        for ci, buf in enumerate(chunks):
            lg = model(mx.array([buf], dtype=mx.int32), cache=caches)
            mx.eval(lg)
            total_toks += len(buf)
            if (ci + 1) % 4 == 0:
                mx.clear_cache()
                pf_gib = _phys_footprint_gib()
                if pf_gib > oom_guard_gib:
                    close_qwen4_cache(caches)
                    raise MemoryError(f"OOM safety guard tripped: phys_footprint={pf_gib:.2f} GiB > {oom_guard_gib:.1f} GiB")
        t_pre = time.perf_counter() - t_pre0
        pre_stats = qwen4_cache_stats(caches)
        first_hkv_live = next(c for c in caches if isinstance(c, HorizonQwen4LayerCache))
        n_sboxes_live = int(first_hkv_live.n_sboxes)

        # 1. Exact needle recall probe
        c_q = snapshot_qwen4_cache(caches)
        q_ids = mx.array(
            [tok.encode(f"\n\nQuestion: What is the passkey for {needle_key}?\nAnswer: The passkey for {needle_key} is", add_special_tokens=False)],
            dtype=mx.int32,
        )
        lg = model(q_ids, cache=c_q)
        mx.eval(lg)
        nxt = int(mx.argmax(lg[0, -1]).item())
        out_ids = [nxt]
        for _ in range(15):
            if nxt in stop_ids:
                break
            lg = model(mx.array([[nxt]], dtype=mx.int32), cache=c_q)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out_ids.append(nxt)
        pred = tok.decode(out_ids, skip_special_tokens=True).strip()
        close_qwen4_cache(c_q)

        # 2. Sustained staggered async decode arm (exercises live AES-256-GCM decrypt inside AsyncL4Prefetcher)
        c_sd = snapshot_qwen4_cache(caches)
        full_layers = [lc for lc in c_sd if isinstance(lc, HorizonQwen4LayerCache)]
        n_full = max(1, len(full_layers))
        for j, lc in enumerate(full_layers):
            lc._drain_prefetch()
            lc.refresh_interval = refresh_interval
            lc.async_prefetch = True
            lc.refresh_phase = (j * refresh_interval) // n_full
            lc._dec_k = None
            lc._dec_v = None
            lc._dec_age = 0
        tok_cur = mx.array([[42]], dtype=mx.int32)
        mx.eval(model(tok_cur, cache=c_sd))
        for j, lc in enumerate(full_layers):
            lc._drain_prefetch()
            lc._refresh_count = 0
            lc._async_prefetch_hits = 0
            lc._async_prefetch_wait_ms = 0.0
            lc.flush_phase = j
            lc._dec_age = 1 + (j * refresh_interval) // n_full

        step_ms: list[float] = []
        gen_seq: list[int] = []
        t_d0 = time.perf_counter()
        for _ in range(n_gen):
            ts0 = time.perf_counter()
            lg_d = model(tok_cur, cache=c_sd)
            mx.eval(lg_d)
            tok_cur = mx.argmax(lg_d[:, -1:, :], axis=-1).astype(mx.int32)
            gen_seq.append(int(tok_cur[0, 0].item()))
            step_ms.append((time.perf_counter() - ts0) * 1000.0)
        t_dec = time.perf_counter() - t_d0
        tot_ref = sum(lc._refresh_count for lc in full_layers)
        tot_hits = sum(lc._async_prefetch_hits for lc in full_layers)
        tot_wait = sum(lc._async_prefetch_wait_ms for lc in full_layers)
        close_qwen4_cache(c_sd)
        mx.clear_cache()

        sec_checks = None
        if run_security_checks and encrypt_l4 and encryption_key is not None:
            sdir = Path(td) / "saved_enc"
            t_sv0 = time.perf_counter()
            save_qwen4_session(caches, sdir, model_id="qwen4-35b-crypto-bench")
            save_ms = (time.perf_counter() - t_sv0) * 1000.0

            t_ld0 = time.perf_counter()
            reloaded = load_qwen4_session(
                sdir, encryption_key=encryption_key, require_encryption=True, async_prefetch=True
            )
            open_ms = (time.perf_counter() - t_ld0) * 1000.0
            lg_r = model(q_ids, cache=reloaded)
            mx.eval(lg_r)
            nxt_r = int(mx.argmax(lg_r[0, -1]).item())
            out_r = [nxt_r]
            for _ in range(15):
                if nxt_r in stop_ids:
                    break
                lg_r = model(mx.array([[nxt_r]], dtype=mx.int32), cache=reloaded)
                mx.eval(lg_r)
                nxt_r = int(mx.argmax(lg_r[0, -1]).item())
                out_r.append(nxt_r)
            resumed_pred = tok.decode(out_r, skip_special_tokens=True).strip()
            close_qwen4_cache(reloaded)

            # Live 1-bit disk tamper checks across .kv, .idx page, .sbox, state.npz.enc, and meta.json!
            first_kv = sorted(sdir.glob("L*.kv"))[0]
            first_idx = first_kv.with_suffix(".idx")
            first_sbox = first_kv.with_suffix(".sbox")
            tamper_results: dict[str, bool] = {}

            for tag, fpath, mode in [
                ("kv", first_kv, "kv"),
                ("idx_page", first_idx, "idx"),
                ("sbox", first_sbox, "sbox"),
                ("state_blob", sdir / "state.npz.enc", "load"),
                ("meta_mac", sdir / "meta.json", "meta"),
            ]:
                orig = fpath.read_bytes()
                caught = False
                try:
                    if mode == "meta":
                        d = json.loads(orig.decode("utf-8"))
                        first_fa = next(lm for lm in d["layers"] if lm.get("type") == "hkv_full_attn")
                        first_fa["offset"] = int(first_fa["offset"]) + 1
                        fpath.write_text(json.dumps(d))
                    else:
                        bad = bytearray(orig)
                        bad[min(32, len(bad) - 1)] ^= 0x01
                        fpath.write_bytes(bytes(bad))
                    if mode in ("load", "meta"):
                        try:
                            load_qwen4_session(sdir, encryption_key=encryption_key)
                        except L4IntegrityError:
                            caught = True
                    else:
                        r_bad = load_qwen4_session(sdir, encryption_key=encryption_key, async_prefetch=False)
                        try:
                            fh = next(c for c in r_bad if isinstance(c, HorizonQwen4LayerCache))
                            if mode == "kv":
                                fh.read_kv_blocks_raw(np.array([0], dtype=np.int32))
                            elif mode == "idx":
                                fh.read_idx_range(0, 64)
                            elif mode == "sbox":
                                fh.read_sbox_range(0, 1)
                        except L4IntegrityError:
                            caught = True
                        finally:
                            close_qwen4_cache(r_bad)
                finally:
                    fpath.write_bytes(orig)
                tamper_results[tag] = caught

            # Separate true ephemeral-key session test: fail-closed save + instant crypto-shred on close()
            eph_caches = make_qwen4_horizonkv_cache(
                model, disk_dir=Path(td) / "eph_live", hot_window=512, encrypt_l4=True, encryption_key=None
            )
            eph_sc = next(c._session_cipher for c in eph_caches if isinstance(c, HorizonQwen4LayerCache))
            eph_master = eph_sc._master_key
            eph_save_refused = False
            try:
                save_qwen4_session(eph_caches, Path(td) / "eph_should_fail")
            except ValueError:
                eph_save_refused = True
            close_qwen4_cache(eph_caches)
            eph_shred_ok = bool(eph_sc.is_shredded and all(b == 0 for b in eph_master))

            sec_checks = {
                "encrypted_state_blob": (sdir / "state.npz.enc").exists() and not (sdir / "state.npz").exists(),
                "save_session_ms": round(save_ms, 1),
                "cold_open_ms": round(open_ms, 2),
                "cold_resume_hit": bool(needle_val in resumed_pred),
                "cold_resume_exact_token_match": bool(out_r == out_ids),
                "tamper_rejected": tamper_results,
                "all_5_tamper_vectors_rejected": all(tamper_results.values()),
                "ephemeral_save_refused_without_key": eph_save_refused,
                "ephemeral_crypto_shred_verified_on_close": eph_shred_ok,
            }

        close_qwen4_cache(caches)

        arr = np.array(step_ms, dtype=np.float64)
        peak_gib = mx.get_peak_memory() / (1024**3)
        mx.clear_cache()
        gc.collect()
        return {
            "encrypt_l4": encrypt_l4,
            "tokens": total_toks,
            "n_sboxes": n_sboxes_live,
            "exercises_superbox_sbox_scan": bool(n_sboxes_live > 400),
            "prefill_s": round(t_pre, 2),
            "prefill_tok_s": round(total_toks / max(1e-6, t_pre), 1),
            "peak_gpu_gib": round(peak_gib, 3),
            "l4_nvme_mib": pre_stats["l4_nvme_mib"],
            "needle_hit": bool(needle_val in pred),
            "needle_tokens": out_ids,
            "needle_pred": pred[:36],
            "decode_n_gen": n_gen,
            "decode_tok_s": round(n_gen / max(1e-6, t_dec), 2),
            "decode_p50_ms": round(float(np.percentile(arr, 50)), 2),
            "decode_p99_ms": round(float(np.percentile(arr, 99)), 2),
            "decode_max_ms": round(float(arr.max()), 2),
            "total_layer_refreshes": int(tot_ref),
            "async_prefetch_hits": int(tot_hits),
            "async_prefetch_wait_ms_per_hit": round(tot_wait / max(1, tot_hits), 3),
            "decode_token_ids": gen_seq,
            "decode_tokens_sha256": hashlib.sha256(json.dumps(gen_seq).encode("ascii")).hexdigest(),
            "security_checks": sec_checks,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit-text")
    ap.add_argument("--tokens", type=int, default=131072)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--n-gen", type=int, default=128)
    ap.add_argument("--refresh-interval", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--settle-s", type=float, default=10.0)
    ap.add_argument("--out", default="reports/phase10_v030_crypto_receipt.json")
    args = ap.parse_args()

    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(2 * 1024**3)

    import cryptography
    import mlx_lm

    dev_info = mx.device_info() if hasattr(mx, "device_info") else {}
    hw_str = f"{dev_info.get('architecture', platform.machine())} ({dev_info.get('memory_size', 0) / (1024**3):.0f} GiB unified)"
    repo_root = Path(__file__).resolve().parent.parent
    from horizonkv.native import native_info

    ninfo = dict(native_info())
    ninfo.pop("path", None)
    zig_src = repo_root / "horizonkv/_native/hkv_native.zig"
    provenance = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": {
            "horizonkv/crypto.py": _sha256_file(repo_root / "horizonkv/crypto.py"),
            "horizonkv/_native/hkv_native.zig": _sha256_file(zig_src) if zig_src.exists() else "",
            "palimpsest/mlx_x0/qwen4_hkv.py": _sha256_file(repo_root / "palimpsest/mlx_x0/qwen4_hkv.py"),
            "scripts/47_bench_v030_crypto_overhead.py": _sha256_file(repo_root / "scripts/47_bench_v030_crypto_overhead.py"),
        },
        "native_core": ninfo,
        "argv": sys.argv,
        "python": platform.python_version(),
        "mlx": getattr(mx, "__version__", "?"),
        "mlx_lm": getattr(mlx_lm, "__version__", "?"),
        "cryptography": getattr(cryptography, "__version__", "?"),
        "hardware": hw_str,
        "seed": 2026,
        "repeats": int(args.repeats),
        "settle_s": float(args.settle_s),
    }

    model, tok = load(args.model)
    mx.eval(model.parameters())
    mx.clear_cache()
    patch_qwen4_with_horizonkv(model)
    stop_ids = _stop_ids(tok)

    docs = wikitext_documents()
    rng = random.Random(2026)
    order = list(range(len(docs)))
    rng.shuffle(order)
    enc_docs = [tok.encode(docs[i], add_special_tokens=False) for i in order]

    needle_key = "obsidian-cipher-404"
    needle_val = "7419283"
    ftoks = tok.encode(f"\n\nImportant Archive Record: The passkey for {needle_key} is {needle_val}.\n\n", add_special_tokens=False)
    needle_pos = args.tokens // 3

    chunks: list[list[int]] = []
    doc_idx, doc_off, pos = 0, 0, 0
    planted = False
    while pos < args.tokens:
        c = min(args.chunk_size, args.tokens - pos)
        buf: list[int] = []
        while len(buf) < c:
            cur = enc_docs[doc_idx % len(enc_docs)]
            take = min(c - len(buf), len(cur) - doc_off)
            buf.extend(cur[doc_off : doc_off + take])
            doc_off += take
            if doc_off >= len(cur):
                doc_idx += 1
                doc_off = 0
        if (not planted) and pos <= needle_pos < pos + c:
            off = max(0, min(c - len(ftoks), needle_pos - pos))
            buf[off : off + len(ftoks)] = ftoks
            planted = True
        chunks.append(buf)
        pos += c

    print(
        f"\n=== HORIZONKV v0.3.0 AES-256-GCM INTERLEAVED OVERHEAD BENCHMARK ({args.tokens:,} TOKENS, {args.repeats} PAIRS) ===",
        flush=True,
    )
    plain_runs: list[dict] = []
    enc_runs: list[dict] = []
    for r_i in range(args.repeats):
        if r_i > 0 and args.settle_s > 0:
            time.sleep(args.settle_s)
        pr = _run_arm(
            model, tok, chunks, needle_key, needle_val,
            encrypt_l4=False, encryption_key=None, n_gen=args.n_gen,
            refresh_interval=args.refresh_interval, stop_ids=stop_ids, run_security_checks=False,
        )
        plain_runs.append(pr)
        print(
            f"  [R{r_i+1} PLAINTEXT ] prefill={pr['prefill_tok_s']:6.1f} tok/s ({pr['prefill_s']:5.2f}s) | "
            f"decode={pr['decode_tok_s']:5.2f} tok/s | p50={pr['decode_p50_ms']:5.2f}ms p99={pr['decode_p99_ms']:5.2f}ms | "
            f"nvme={pr['l4_nvme_mib']:.1f}MiB | sboxes={pr['n_sboxes']} | hit={pr['needle_hit']}",
            flush=True,
        )
        if args.settle_s > 0:
            time.sleep(args.settle_s)
        key = generate_l4_key()
        er = _run_arm(
            model, tok, chunks, needle_key, needle_val,
            encrypt_l4=True, encryption_key=key, n_gen=args.n_gen,
            refresh_interval=args.refresh_interval, stop_ids=stop_ids,
            run_security_checks=(r_i == 0),
        )
        enc_runs.append(er)
        print(
            f"  [R{r_i+1} AES256-GCM] prefill={er['prefill_tok_s']:6.1f} tok/s ({er['prefill_s']:5.2f}s) | "
            f"decode={er['decode_tok_s']:5.2f} tok/s | p50={er['decode_p50_ms']:5.2f}ms p99={er['decode_p99_ms']:5.2f}ms | "
            f"nvme={er['l4_nvme_mib']:.1f}MiB | sboxes={er['n_sboxes']} | hit={er['needle_hit']}",
            flush=True,
        )

    def _agg(runs: list[dict], field: str) -> dict:
        vals = np.array([float(x[field]) for x in runs], dtype=np.float64)
        return {
            "mean": round(float(vals.mean()), 2),
            "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 2),
            "values": [round(float(v), 2) for v in vals.tolist()],
        }

    paired_prefill_pcts = [
        round(100.0 * (er["prefill_s"] - pr["prefill_s"]) / max(1e-6, pr["prefill_s"]), 2)
        for pr, er in zip(plain_runs, enc_runs)
    ]
    paired_decode_pcts = [
        round(100.0 * (er["decode_tok_s"] - pr["decode_tok_s"]) / max(1e-6, pr["decode_tok_s"]), 2)
        for pr, er in zip(plain_runs, enc_runs)
    ]
    all_decode_mismatches = [
        sum(int(a != b) for a, b in zip(pr["decode_token_ids"], er["decode_token_ids"]))
        for pr, er in zip(plain_runs, enc_runs)
    ]

    # Strip full 128-int lists from secondary runs to keep JSON tidy while preserving full SHA-256 + mismatch count
    for pr in plain_runs[1:]:
        pr.pop("decode_token_ids", None)
    for er in enc_runs[1:]:
        er.pop("decode_token_ids", None)

    p_pre = _agg(plain_runs, "prefill_tok_s")
    e_pre = _agg(enc_runs, "prefill_tok_s")
    p_dec = _agg(plain_runs, "decode_tok_s")
    e_dec = _agg(enc_runs, "decode_tok_s")
    p_p50 = _agg(plain_runs, "decode_p50_ms")
    e_p50 = _agg(enc_runs, "decode_p50_ms")
    p_p99 = _agg(plain_runs, "decode_p99_ms")
    e_p99 = _agg(enc_runs, "decode_p99_ms")
    nvme_overhead_pct = round(
        100.0 * (enc_runs[0]["l4_nvme_mib"] - plain_runs[0]["l4_nvme_mib"]) / max(1e-6, plain_runs[0]["l4_nvme_mib"]),
        2,
    )

    sec = enc_runs[0]["security_checks"]
    receipt = {
        "provenance": provenance,
        "model": args.model,
        "scheme": "aes-256-gcm-v1",
        "tokens": args.tokens,
        "n_sboxes": enc_runs[0]["n_sboxes"],
        "exercises_superbox_sbox_scan": enc_runs[0]["exercises_superbox_sbox_scan"],
        "refresh_interval": args.refresh_interval,
        "n_gen": args.n_gen,
        "repeats": args.repeats,
        "plaintext_runs": plain_runs,
        "encrypted_runs": enc_runs,
        "summary": {
            "plaintext_prefill_tok_s": p_pre,
            "encrypted_prefill_tok_s": e_pre,
            "prefill_time_overhead_pct_mean": round(float(np.mean(paired_prefill_pcts)), 2),
            "prefill_time_overhead_pct_std": round(float(np.std(paired_prefill_pcts, ddof=1)) if len(paired_prefill_pcts) > 1 else 0.0, 2),
            "prefill_time_overhead_pct_per_round": paired_prefill_pcts,
            "plaintext_decode_tok_s": p_dec,
            "encrypted_decode_tok_s": e_dec,
            "decode_tok_s_delta_pct_mean": round(float(np.mean(paired_decode_pcts)), 2),
            "decode_tok_s_delta_pct_std": round(float(np.std(paired_decode_pcts, ddof=1)) if len(paired_decode_pcts) > 1 else 0.0, 2),
            "decode_tok_s_delta_pct_per_round": paired_decode_pcts,
            "plaintext_decode_p50_ms": p_p50,
            "encrypted_decode_p50_ms": e_p50,
            "plaintext_decode_p99_ms": p_p99,
            "encrypted_decode_p99_ms": e_p99,
            "plaintext_nvme_mib": plain_runs[0]["l4_nvme_mib"],
            "encrypted_nvme_mib": enc_runs[0]["l4_nvme_mib"],
            "nvme_size_overhead_pct": nvme_overhead_pct,
            "exact_needle_tokens_match_all_rounds": all(
                pr["needle_tokens"] == er["needle_tokens"] for pr, er in zip(plain_runs, enc_runs)
            ),
            "decode_token_mismatches_per_round_of_128": all_decode_mismatches,
            "exact_decode_tokens_match_all_128": all(m == 0 for m in all_decode_mismatches),
            "all_5_tamper_vectors_rejected": bool(sec["all_5_tamper_vectors_rejected"]),
            "ephemeral_save_refused_without_key": bool(sec["ephemeral_save_refused_without_key"]),
            "ephemeral_crypto_shred_verified_on_close": bool(sec["ephemeral_crypto_shred_verified_on_close"]),
            "save_session_ms": sec["save_session_ms"],
            "cold_open_ms": sec["cold_open_ms"],
            "cold_resume_exact_token_match": bool(sec["cold_resume_exact_token_match"]),
        },
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2))
    print("\nSummary:", json.dumps(receipt["summary"], indent=2), flush=True)
    print(f"Saved interleaved crypto overhead receipt -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
