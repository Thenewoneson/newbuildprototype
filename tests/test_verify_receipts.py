"""Mutation, adversarial, and receipt-side tests for `scripts/verify_receipts.py`."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_verifier():
    path = REPO_ROOT / "scripts" / "verify_receipts.py"
    spec = importlib.util.spec_from_file_location("verify_receipts", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_VERIFIER = _load_verifier()


def _stage_isolated_repo(root: Path, readme_text: str) -> None:
    """Create a symlink-free isolated repo root for receipt/README mutation tests (Windows-safe, Issue #25)."""
    shutil.copytree(REPO_ROOT / "reports", root / "reports")
    (root / "README.md").write_text(readme_text, encoding="utf-8")
    # Materialize lightweight stubs for every existing relative Markdown link target outside reports/
    for target in re.findall(r"\]\(([^)]+)\)", readme_text):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        clean = target.split("#", 1)[0]
        if not clean or clean == "README.md" or clean.startswith("reports/"):
            continue
        src = REPO_ROOT / clean
        dst = root / clean
        if dst.exists() or not src.exists():
            continue
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.touch()


class TestVerifyReceipts(unittest.TestCase):
    def _verify_mutated_readme(self, old: str, new: str) -> list[str]:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(readme.count(old), 1, f"Expected exactly 1 occurrence of {old!r}, got {readme.count(old)}")
        mutated = readme.replace(old, new, 1)
        self.assertNotEqual(mutated, readme)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _stage_isolated_repo(root, mutated)
            return _VERIFIER.verify_all(root)

    def _verify_mutated_receipt(self, filename: str, mutator) -> list[str]:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _stage_isolated_repo(root, readme)
            target = root / "reports" / filename
            data = json.loads(target.read_text(encoding="utf-8"))
            mutator(data)
            target.write_text(json.dumps(data), encoding="utf-8")
            return _VERIFIER.verify_all(root)

    def _assert_readme_fails(self, old: str, new: str, expected_substr: str) -> None:
        errs = self._verify_mutated_readme(old, new)
        self.assertTrue(errs, f"Expected failure mutating {old!r} -> {new!r}, but passed!")
        self.assertTrue(any(expected_substr in e for e in errs), f"Expected {expected_substr!r} in {errs}")

    def _assert_receipt_fails(self, filename: str, mutator, expected_substr: str) -> None:
        errs = self._verify_mutated_receipt(filename, mutator)
        self.assertTrue(errs, f"Expected failure mutating receipt {filename}, but passed!")
        self.assertTrue(any(expected_substr in e for e in errs), f"Expected {expected_substr!r} in {errs}")

    def test_clean_repo_passes(self) -> None:
        self.assertEqual(_VERIFIER.verify_all(REPO_ROOT), [])

    # --- All 7 exact Issue #2 cases (Stock vs HKV 1M recall tested separately) ---

    def test_issue2_qwen4_1m_stock_recall(self) -> None:
        self._assert_readme_fails(
            "| **1M 8-needle recall (`5%..95%` depths)** | `8/8 (100.0%)` | `8/8 (100.0%)` | **`8/8 (100.0%)`** |",
            "| **1M 8-needle recall (`5%..95%` depths)** | `1/8 (100.0%)` | `8/8 (100.0%)` | **`8/8 (100.0%)`** |",
            "T1.recall.stock",
        )

    def test_issue2_qwen4_1m_hkv_recall(self) -> None:
        self._assert_readme_fails(
            "| **1M 8-needle recall (`5%..95%` depths)** | `8/8 (100.0%)` | `8/8 (100.0%)` | **`8/8 (100.0%)`** |",
            "| **1M 8-needle recall (`5%..95%` depths)** | `8/8 (100.0%)` | `8/8 (100.0%)` | **`1/8 (100.0%)`** |",
            "T1.recall.v030",
        )

    def test_issue2_qwen4_1m_stock_prefill(self) -> None:
        self._assert_readme_fails("| **`554.3 tok/s`** |", "| **`154.3 tok/s`** |", "T1.prefill.stock")

    def test_issue2_qwen4_1m_kv_ratio(self) -> None:
        self._assert_readme_fails("(`493.9×`)", "(`901.9×`)", "T1.active_kv.v030")

    def test_issue2_mla_128k_stock_peak_gpu(self) -> None:
        self._assert_readme_fails("| Stock MLX MLA | `128K, B=1` | `50.73 GiB` |", "| Stock MLX MLA | `128K, B=1` | `5.73 GiB` |", "T4.s128.peak")

    def test_issue2_llama_128k_teacher_peak_gpu(self) -> None:
        self._assert_readme_fails("`32,846.0 MiB`", "`92,846.0 MiB`", "T7.L8_T_B1.peak")

    def test_issue2_longbench_hotpotqa_hkv_bf16(self) -> None:
        self._assert_readme_fails(
            "| `HKV+L4 bf16` | `56.6 MiB` | `282 MiB` | `52.83` |",
            "| `HKV+L4 bf16` | `56.6 MiB` | `282 MiB` | `99.99` |",
            "T9.PALIMPSEST-X3+L4 bf16 (56.6MiB GPU).hotpotqa",
        )

    def test_issue2_ruler_teacher_32k(self) -> None:
        self._assert_readme_fails("Teacher `91.7 / 94.5 / 100.0 / 100.0%`", "Teacher `91.7 / 14.5 / 100.0 / 100.0%`", "Bullet.RULER")

    # --- Reconciled disputed claims must stay rejected if reintroduced ---

    def test_disputed_claims_rejected(self) -> None:
        self._assert_readme_fails("≈`31m 32s` re-prefill (derived)", "`31m 45s` re-prefill", "T1.resume.stock")
        self._assert_readme_fails(
            "*(drifts; streaming recall not reported in receipt)*",
            "*(drifts; 2/8 @ 16K)*",
            "T4.h64.recall",
        )

    # --- Adversarial bypasses ---

    def test_adversarial_context_batch_and_annotation_bypasses(self) -> None:
        self._assert_readme_fails("(**`7/8`** @ 16K)", "(**`7/8`** @ 64K)", "T4.lw64.recall")
        self._assert_readme_fails("| Stock MLX MLA | `64K, B=1` | `29.70 GiB` |", "| Stock MLX MLA | `64K, B=99` | `29.70 GiB` |", "T4.s64.ctx")
        self._assert_readme_fails("| Stock MLX MLA | `64K, B=1` | `29.70 GiB` |", "| Stock MLX MLA | `64K, B=1` | `29.70 GiB; B=999` |", "T4.s64.peak")
        self._assert_readme_fails("| HorizonKV MLA (streaming `O(1)` prefill, drifts) | `64K, B=1` | `8.49 GiB` |", "| HorizonKV MLA (streaming `O(1)` prefill, drifts) | `64K, B=1` | `8.49 GiB; 20 probes` |", "T4.h64.peak")

    def test_adversarial_units_signs_labels_placeholders_and_tie_bounds(self) -> None:
        self._assert_readme_fails("| **`554.3 tok/s`** |", "| **`554.3M tok/s`** |", "T1.prefill.stock")
        self._assert_readme_fails("`5.81 s` / `17.0 ms` / `623.4 ms`", "`5.81 s` / `−17.0 ms` / `623.4 ms`", "T1.resume.v021")
        self._assert_readme_fails("`56.5 tok/s` (`p99=81.9ms`)", "`56.5 tok/s` (`p99=81.8ms`)", "T1.decode_ri32.v021")
        self._assert_readme_fails("`56.5 tok/s` (`p99=81.9ms`)", "`56.5 tok/s` (`p99=82.1ms`)", "T1.decode_ri32.v021")
        self._assert_readme_fails("| **`486.7`** (`0.64×`) | n/a | **`3/8`** (**`7/8`** @ 16K) |", "| **`486.7`** (`0.64×`) | 99.9 | **`3/8`** (**`7/8`** @ 16K) |", "T4.lw64.decode")

    def test_adversarial_table_structure_headers_and_rows(self) -> None:
        self._assert_readme_fails(
            "| Mode (`DeepSeek-Coder-V2-Lite-4bit`) | Context / Mode | Peak GPU RAM | Hot GPU KV | `L4` NVMe | Prefill (`tok/s`) | Decode (`tok/s`) | Recall |",
            "| Mode (`DeepSeek-Coder-V2-Lite-4bit`) | Context / Mode | Peak GPU RAM | Hot GPU KV | `L4` NVMe | Prefill (`ms`) | Decode (`tok/s`) | Recall |",
            "T4.headers",
        )
        extra_row = "\n| Fake row | `128K, B=1` | `1.00 GiB` | `1.00 MiB` | `0.0 MiB` | `1.0` | `1.0` | n/a |"
        self._assert_readme_fails(
            "| HorizonKV MLA (streaming `O(1)` prefill) | `128K, B=4` | `8.54 GiB` | `62.86 MiB` *(hot)* | `8,823.7 MiB` | `3,293.9` | `26.7` | n/a |",
            "| HorizonKV MLA (streaming `O(1)` prefill) | `128K, B=4` | `8.54 GiB` | `62.86 MiB` *(hot)* | `8,823.7 MiB` | `3,293.9` | `26.7` | n/a |" + extra_row,
            "T4.rows",
        )
        extra_table = "\n| Col | Val |\n|---|---:|\n| Foo | `123` |\n"
        self._assert_readme_fails("## Reproduction commands", extra_table + "\n## Reproduction commands", "Expected 24 README benchmark tables")

    def test_adversarial_prose_bullets_extra_text_and_duplicates(self) -> None:
        ruler_prefix = "- Custom synthetic RULER-style subset"
        self._assert_readme_fails(
            "not the official NVIDIA RULER suite.",
            "not the official NVIDIA RULER suite; extra score 99.9%.",
            "Bullet.RULER",
        )
        dup = f"\n{ruler_prefix} (conflicting duplicate 12.3%)"
        self._assert_readme_fails(
            "not the official NVIDIA RULER suite.",
            "not the official NVIDIA RULER suite." + dup,
            "expected exactly 1 bullet",
        )
        self._assert_readme_fails("`+4.29%` (`KL 0.0882`)", "`+9.29%` (`KL 0.0882`)", "Bullet.LlamaProse.bf16")
        self._assert_readme_fails("`16.48 GiB` Host RAM", "`12.48 GiB` Host RAM", "Bullet.Llama1M")

    # --- Additional tables (KL, CA, Offload, Qwen3, Antisat, LongBench, v0.4.0, Community GPU) ---

    def test_other_tables_catch_mutations(self) -> None:
        self._assert_readme_fails("`-2.21%`", "`-9.99%`", "T_KL.32768.dppl")
        self._assert_readme_fails("(`32.1×`)", "(`42.1×`)", "T_CA.horizonkv.kv")
        self._assert_readme_fails("`14.2×`", "`24.2×`", "T5.horizonkv_nvme_box_bound_l4.ratio")
        self._assert_readme_fails("`18.91 GiB` L4", "`14.91 GiB` L4", "T6.h256.peak")
        self._assert_readme_fails("`7.2×` slower", "`3.2×` slower", "T8.nvme.qtime")
        self._assert_readme_fails("`57.78%` (`98.9%`)", "`57.78%` (`91.9%`)", "T9.PALIMPSEST-X3+L4 bf16 (56.6MiB GPU).avg5")
        self._assert_readme_fails("`58.12%`", "`51.12%`", "T9.PALIMPSEST-X3+L4 bf16 (56.6MiB GPU).avg6")

    def test_v040_and_community_gpu_tables_catch_mutations(self) -> None:
        self._assert_readme_fails("| **`SBOX-8` disk mode (Zig v0.4 default)** | **`384.3`** |", "| **`SBOX-8` disk mode (Zig v0.4 default)** | **`284.3`** |", "V040_T1.sbox8_disk_zig_v040.first")
        self._assert_readme_fails("**`1,486.27 ± 13.20 tok/s`**", "**`1,986.27 ± 13.20 tok/s`**", "V040_T2.prefill[3]")
        self._assert_readme_fails("| `32,768` tok · Stock Full-KV | `11/12` | `4/4` | `3/4` | `4/4` | `806.25 MiB` |", "| `32,768` tok · Stock Full-KV | `11/12` | `4/4` | `3/4` | `4/4` | `803.12 MiB` |", "V040_T3.32768_stock.kv")
        self._assert_readme_fails("`380,790.2`", "`480,790.2`", "T_GPU_MLA.rocm_1l.prefill")
        self._assert_readme_fails("`117.89 ms`", "`17.89 ms`", "T_GPU_MLA.win_5070.open")
        self._assert_readme_fails("`145.23 ms` save", "`140.73 ms` save", "Bullet.V040.Qwen35")
        self._assert_readme_fails("`10.48×` (`3,089.06 -> 294.63 ms`", "`10.48×` (`3,089.06 -> 194.63 ms`", "Bullet.T4Sustained")

    def test_v050_tables_and_receipts_catch_mutations(self) -> None:
        self._assert_readme_fails(
            "**`2,301.7`** (`114.5×` vs stream)",
            "**`2,999.9`** (`114.5×` vs stream)",
            "V050_T1.qwen25_7b_1m_gqa_32k_layerwise.prefill",
        )
        self._assert_readme_fails(
            "**`287.9 / 282.1`**",
            "**`105.1 / 282.1`**",
            "V050_T2.ram_first_full.query",
        )
        self._assert_readme_fails(
            "`full_restore=68.63 ms` (`cos=0.99998`)",
            "`full_restore=15.38 ms` (`cos=0.99998`)",
            "V050_T3.c4[2]",
        )
        self._assert_readme_fails(
            "saved in `577.33 ms`, reopened cold in `69.21 ms`",
            "saved in `577.33 ms`, reopened cold in `19.21 ms`",
            "Bullet.V050.LayerwiseColdResume",
        )
        self._assert_readme_fails(
            "`20.698 MiB` NVMe at `32,768` tokens",
            "`10.698 MiB` NVMe at `32,768` tokens",
            "Bullet.V050.LazySpill",
        )

        def mut_lw_probe(d):
            d["qwen25_7b_1m_gqa_32k"]["layerwise"]["probes"][0]["hit"] = False

        self._assert_receipt_fails("phase12_v050_layerwise_gqa_mla_receipt.json", mut_lw_probe, "probe[0]: hit=False disagrees")

        def mut_spill(d):
            d["lazy_spill_verification"]["needle_recalled_post_spill"] = False

        self._assert_receipt_fails("phase12_v050_tier_pareto_receipt.json", mut_spill, "needle_recalled_post_spill is not True")

        def mut_hf(d):
            d["check_1_short_context_parity"]["hkv_tokens"][0] = 0

        self._assert_receipt_fails("phase12_v050_hf_torch_mla_mps_e2e_receipt.json", mut_hf, "check_1 token arrays disagree")

    # --- Receipt-side mutation tests (README untouched) ---

    def test_receipt_side_table9_gpu_state_detected(self) -> None:
        def mut(d):
            d["longbench"]["hotpotqa"]["PALIMPSEST-X3+L4 bf16 (56.6MiB GPU)"]["gpu_state_mib"] = 64.0
        self._assert_receipt_fails("phase7_llama31_8b_receipt.json", mut, "T9.PALIMPSEST-X3+L4 bf16 (56.6MiB GPU).kv")

    def test_receipt_side_table9_score_detected(self) -> None:
        def mut(d):
            d["longbench"]["hotpotqa"]["PALIMPSEST-X3+L4 bf16 (56.6MiB GPU)"]["score_pct"] = 50.0
        self._assert_receipt_fails("phase7_llama31_8b_receipt.json", mut, "T9.PALIMPSEST-X3+L4 bf16 (56.6MiB GPU).hotpotqa")

    def test_v030_and_v040_tables_and_receipts_catch_mutations(self) -> None:
        self._assert_readme_fails("**`436.4 tok/s`** (`40m 03s`)", "**`499.9 tok/s`** (`40m 03s`)", "T1.prefill.v030")
        self._assert_readme_fails("| **`0.000000`** | Verified live", "| **`0.000001`** | Verified live", "T1.causality.v030")
        self._assert_readme_fails("| **`80/80`** | **`0.003 ms`** | **`82.98`** | `11.60` | `14.84` | **`15.60`** |", "| **`80/80`** | **`0.003 ms`** | **`82.98`** | `11.60` | `14.84` | **`19.60`** |", "T2.async_staggered_ri32[8]")
        self._assert_readme_fails("| **`80/80`** |", "| **`79/80`** |", "T2.async_staggered_ri32[3]")

        def mut_probe(d):
            d["probes"][0]["hit"] = False
        self._assert_receipt_fails("phase10_v030_1m_receipt.json", mut_probe, "probe[0]: hit=False disagrees")

        def mut_ca(d):
            d["modes"]["horizonkv"]["exact_pass"] = 10
        self._assert_receipt_fails("phase9_coding_agent_qwen4_64k_receipt.json", mut_ca, "recomputed 9")

        def mut_crypto(d):
            d["summary"]["all_5_tamper_vectors_rejected"] = False
        self._assert_receipt_fails("phase10_v030_crypto_receipt.json", mut_crypto, "tamper check failed")
        self._assert_receipt_fails("phase11_v040_zig_crypto_receipt.json", mut_crypto, "tamper check failed")

        def mut_rocm(d):
            d["provenance"]["gpu_arch"] = ""
        self._assert_receipt_fails("phase9_torch_mla_610k_rocm_receipt.json", mut_rocm, "missing provenance.gpu_arch")

    def test_receipt_side_table1_ratio_detected(self) -> None:
        def mut(d):
            d["stock_full_attn_kv_gib"] = 30.0
        self._assert_receipt_fails("phase8_qwen4_35b_stock_1m_receipt.json", mut, "T1.active_kv.v030")

    def test_receipt_side_table4_unit_conversion_detected(self) -> None:
        def mut(d):
            for row in d["isolated_hardware_memory_and_speed"]:
                if row["mode"] == "stock_mla" and row["T"] == 131072:
                    row["peak_gpu_mib"] = 40000.0
        self._assert_receipt_fails("phase9_deepseek_mla_receipt.json", mut, "T4.s128.peak")

    def test_receipt_side_missing_required_key_raises(self) -> None:
        def mut(d):
            del d["hits"]
        with self.assertRaises(KeyError):
            self._verify_mutated_receipt("phase8_qwen4_35b_1m_receipt.json", mut)

    # --- Structural & edge-case regressions ---

    def test_doubled_leading_pipe_fails(self) -> None:
        self._assert_readme_fails(
            "| Stock MLX MLA | `64K, B=1` | `29.70 GiB` |",
            "|| Stock MLX MLA | `64K, B=1` | `29.70 GiB` |",
            "T4.row[0].cols",
        )

    def test_malformed_separator_row_fails(self) -> None:
        self._assert_readme_fails(
            "| Mode (`DeepSeek-Coder-V2-Lite-4bit`) | Context / Mode | Peak GPU RAM | Hot GPU KV | `L4` NVMe | Prefill (`tok/s`) | Decode (`tok/s`) | Recall |\n|---|---|---:|---:|---:|---:|---:|---:|",
            "| Mode (`DeepSeek-Coder-V2-Lite-4bit`) | Context / Mode | Peak GPU RAM | Hot GPU KV | `L4` NVMe | Prefill (`tok/s`) | Decode (`tok/s`) | Recall |\n|---|",
            "T4.separator",
        )

    def test_whitespace_modified_duplicate_bullet_fails(self) -> None:
        self._assert_readme_fails(
            "not the official NVIDIA RULER suite.",
            "not the official NVIDIA RULER suite.\n-  Custom synthetic RULER-style subset (conflicting 12.3%)",
            "expected exactly 1 bullet",
        )

    def test_literal_asterisk_in_code_span_fails(self) -> None:
        self._assert_readme_fails(
            "`p99=81.9ms`",
            "`p99=8*1.9ms`",
            "T1.decode_ri32.v021",
        )

    def test_narrowed_rounding_tie_exception_does_not_leak(self) -> None:
        def mut(d):
            d["sustained_decode_1m"]["refresh_16"]["p99_ms"] = 80.95
        self._assert_receipt_fails("phase8_qwen4_35b_1m_receipt.json", mut, "T1.decode_ri16.v021")

    def test_crypto_mismatch_array_rejects_malformed_values(self) -> None:
        for bad in ([], [0], [1, -1, 0], ["0", 0, 0], [False, 0, 0]):
            with self.subTest(mismatches=bad):
                def mut(d, val=bad):
                    d["summary"]["decode_token_mismatches_per_round_of_128"] = val
                self._assert_receipt_fails(
                    "phase11_v040_zig_crypto_receipt.json",
                    mut,
                    "decode_token_mismatches_per_round_of_128 must be a list of 3 zero ints",
                )

    def test_coding_agent_passed_rejects_non_bool_and_missing(self) -> None:
        for label, mut in (
            ("string_false", lambda d: d["modes"]["horizonkv"]["questions"][0].__setitem__("passed", "false")),
            ("none", lambda d: d["modes"]["horizonkv"]["questions"][0].__setitem__("passed", None)),
            ("missing", lambda d: d["modes"]["horizonkv"]["questions"][0].pop("passed")),
        ):
            with self.subTest(case=label):
                self._assert_receipt_fails(
                    "phase9_coding_agent_qwen4_64k_receipt.json",
                    mut,
                    "non-bool or missing 'passed' at indices [0]",
                )

    def test_coding_agent_exact_pass_rejects_non_int(self) -> None:
        def mut(d):
            d["modes"]["horizonkv"]["exact_pass"] = True
        self._assert_receipt_fails(
            "phase9_coding_agent_qwen4_64k_receipt.json",
            mut,
            "exact_pass must be an int",
        )

    def test_probe_mutations_detected_across_all_three_1m_receipts(self) -> None:
        for fn in (
            "phase8_qwen4_35b_stock_1m_receipt.json",
            "phase8_qwen4_35b_1m_receipt.json",
            "phase10_v030_1m_receipt.json",
        ):
            with self.subTest(receipt=fn):
                def mut(d):
                    d["probes"][0]["hit"] = not bool(d["probes"][0]["hit"])
                self._assert_receipt_fails(fn, mut, f"{fn} probe[0]: hit=")

    def test_thermal_drift_line_rejects_mutation_and_duplicate(self) -> None:
        base = "Receipt: [`reports/phase10_v030_1m_receipt.json`](reports/phase10_v030_1m_receipt.json) (15 s thermal settle between modes, plus an end-of-run `sync_unstaggered_ri32_repeat` verifying `<2%` thermal drift: `76.31 -> 74.79 tok/s`, `p99 82.96 -> 83.70 ms`):"
        self._assert_readme_fails(
            base,
            base.replace("74.79", "70.00"),
            "Line.V030.ThermalDriftRepeat",
        )
        self._assert_readme_fails(
            base,
            base + "\n" + base.replace("74.79", "99.99"),
            "Line.V030.ThermalDriftRepeat: expected exactly 1 line",
        )

    def test_peak_notes_rejects_off_by_hundredth_outside_rounding_pair(self) -> None:
        self._assert_readme_fails(
            "**`-25.40 GiB` (`-44.1%`)** post-probes",
            "**`-25.39 GiB` (`-44.1%`)** post-probes",
            "T1.peak.notes",
        )

    def test_peak_notes_exception_scoped_to_documented_pair(self) -> None:
        self.assertEqual(
            self._verify_mutated_readme(
                "**`-25.40 GiB` (`-44.1%`)** post-probes",
                "**`-25.41 GiB` (`-44.1%`)** post-probes",
            ),
            [],
        )
        base_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(base_readme.count("`31.31 / 32.19 GiB`"), 1)
        exact_readme = base_readme.replace("`31.31 / 32.19 GiB`", "`31.31 / 32.20 GiB`", 1)
        disp_readme = exact_readme.replace(
            "**`-25.40 GiB` (`-44.1%`)** post-probes",
            "**`-25.39 GiB` (`-44.1%`)** post-probes",
            1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _stage_isolated_repo(root, exact_readme)
            target = root / "reports" / "phase10_v030_1m_receipt.json"
            data = json.loads(target.read_text(encoding="utf-8"))
            data["peak_gpu_gib"] = 32.199
            target.write_text(json.dumps(data), encoding="utf-8")

            self.assertEqual(_VERIFIER.verify_all(root), [])

            (root / "README.md").write_text(disp_readme, encoding="utf-8")
            errs = _VERIFIER.verify_all(root)
            self.assertTrue(any("T1.peak.notes" in e for e in errs), f"Expected T1.peak.notes in {errs}")

    def test_coding_agent_questions_rejects_missing_null_and_non_list(self) -> None:
        for label, mut in (
            ("missing", lambda d: d["modes"]["horizonkv"].pop("questions")),
            ("none", lambda d: d["modes"]["horizonkv"].__setitem__("questions", None)),
            ("dict", lambda d: d["modes"]["horizonkv"].__setitem__("questions", {"0": {"passed": True}})),
        ):
            with self.subTest(case=label):
                self._assert_receipt_fails(
                    "phase9_coding_agent_qwen4_64k_receipt.json",
                    mut,
                    "Coding receipt HKV questions must be a list",
                )

    def test_removing_receipt_references_fails(self) -> None:
        self._assert_readme_fails(
            "Receipt: [`reports/phase10_v030_1m_receipt.json`](reports/phase10_v030_1m_receipt.json) (15 s thermal settle between modes, plus an end-of-run `sync_unstaggered_ri32_repeat` verifying `<2%` thermal drift: `76.31 -> 74.79 tok/s`, `p99 82.96 -> 83.70 ms`):",
            "Receipt: removed",
            "Line.V030.ThermalDriftRepeat: expected exactly 1 line",
        )
        self._assert_readme_fails(
            "[`reports/phase10_v030_crypto_receipt.json`](reports/phase10_v030_crypto_receipt.json)",
            "removed",
            "reports/phase10_v030_crypto_receipt.json",
        )

    def test_v051_long_gen_table_and_receipt_mutations_fail(self) -> None:
        self._assert_readme_fails(
            "| HorizonKV NVMe L4 (`ri=32`, async) | `17/18` | `6/6` / `6/6` / `5/6` |",
            "| HorizonKV NVMe L4 (`ri=32`, async) | `18/18` | `6/6` / `6/6` / `6/6` |",
            "V051_T1.hkv_ri32_async.total",
        )
        self._assert_receipt_fails(
            "phase12_v051_qwen4_long_gen_io_receipt.json",
            lambda d: d["arms"]["hkv_ri16_async"]["tasks"]["task1_code_gen"]["grade"].__setitem__("code_tests_passed", 5),
            "task1 recomputed tests",
        )
        self._assert_receipt_fails(
            "phase12_v051_qwen4_long_gen_io_receipt.json",
            lambda d: d["arms"]["hkv_ri16_sync"]["tasks"]["task2_multihop_correction"]["turn_total_io"].__setitem__("l4_read_bytes", 12345),
            "l4_read_bytes != kv + idx + sbox",
        )
        # Tampering underlying text / gen_ids while leaving recorded grade untouched MUST fail!
        def mut_empty_t2(d):
            t2 = d["arms"]["hkv_ri16_sync"]["tasks"]["task2_multihop_correction"]
            t2["text"] = ""
            t2["n_generated_tokens"] = 0
            t2["gen_ids"] = []

        self._assert_receipt_fails(
            "phase12_v051_qwen4_long_gen_io_receipt.json",
            mut_empty_t2,
            "regraded text=0 != recorded checks_passed=6",
        )

        def mut_wrong_active_t2(d):
            t2 = d["arms"]["stock_qsa"]["tasks"]["task2_multihop_correction"]
            t2["text"] = (
                "## 1. ACTIVE POLICY\n"
                "- MAX_RETRY_BUDGET: 99\n"
                "- PRIMARY_REGION: us-east-1\n"
                "- TOKEN_TTL_SEC: 120\n"
                "## 2. POLICY CHANGES\n"
                "Erratum v2 changed 7->19, eu-west-2->ap-northeast-1, TOKEN_TTL_SEC=900, backoff_cap=76.\n"
                "## 3. DERIVED COMPUTATION\n"
                "backoff_cap = 396\n"
            )

        self._assert_receipt_fails(
            "phase12_v051_qwen4_long_gen_io_receipt.json",
            mut_wrong_active_t2,
            "regraded text=",
        )

    def test_v070_multimodel_tables_and_receipt_mutations_fail(self) -> None:
        self._assert_readme_fails(
            "| **`Phi-3.5 8K 32-Head MHA (d=96) · mha_res_int8`** | `16` | **`0.999793`** | **`0.002436`** |",
            "| **`Phi-3.5 8K 32-Head MHA (d=96) · mha_res_int8`** | `16` | **`0.999793`** | **`0.009999`** |",
            "V070_T0.mha_res_int8.kl",
        )
        self._assert_readme_fails(
            "| **`wht4`** | **`296.0`** | `377.22` | **`3.89×`** |",
            "| **`wht4`** | **`296.0`** | `377.22` | **`9.89×`** |",
            "V070_T1.wht4.blk_x",
        )
        self._assert_readme_fails(
            "| **`torch_mla_res_wht4 (0 B res + WHT-4)`** | **`0.927255`** |",
            "| **`torch_mla_res_wht4 (0 B res + WHT-4)`** | **`0.999999`** |",
            "V070_T2.torch_mla_res_wht4.cos",
        )
        self._assert_receipt_fails(
            "v070_frontier_multimodel_receipt.json",
            lambda d: d["theorem2b"].__setitem__("violation_rate", 0.04),
            "Theorem 2b check failed",
        )
        self._assert_receipt_fails(
            "v070_frontier_multimodel_receipt.json",
            lambda d: d["corpus"].__setitem__("wraps", 1),
            "corpus.wraps != 0",
        )
        self._assert_receipt_fails(
            "v070_frontier_multimodel_receipt.json",
            lambda d: d["torch_deepseek_v3"]["deepseek_v3_single_layer_scale"]["codecs"]["wht4"].__setitem__("handoff_valid", False),
            "handoff_valid is not True",
        )

    def test_v080_fused_flash_mbox_table_and_receipt_mutations_fail(self) -> None:
        self._assert_readme_fails(
            "| **`DeepSeek-V2-Lite 16K MLA · mla_res_wht4_ri16 (RoPE-inv)`** | `16` | **`0.992908`** | **`0.002270`** |",
            "| **`DeepSeek-V2-Lite 16K MLA · mla_res_wht4_ri16 (RoPE-inv)`** | `16` | **`0.992908`** | **`0.099999`** |",
            "V080_T0.mla_res_wht4_ri16.kl",
        )
        self._assert_readme_fails(
            "| **`Qwen2.5-7B 8K GQA · gqa_res_int8 (fused+.mbox)`** | `16` | **`0.978412`** | **`0.132169`** | **`0.3670`** | `25.4810` | **`28/32`** | `45.74` | **`0.42`** | `216.11 / 27.12 / 256.53` | **`27.96`** |",
            "| **`Qwen2.5-7B 8K GQA · gqa_res_int8 (fused+.mbox)`** | `16` | **`0.978412`** | **`0.132169`** | **`0.3670`** | `25.4810` | **`28/32`** | `45.74` | **`27.54`** | `216.11 / 27.12 / 256.53` | **`27.96`** |",
            "V080_T0.gqa_res_int8.host",
        )
        self._assert_receipt_fails(
            "v080_fused_flash_mbox_receipt.json",
            lambda d: d.__setitem__("rotated_wht_max_err", 0.05),
            "rotated_wht_max_err",
        )
        self._assert_receipt_fails(
            "v080_fused_flash_mbox_receipt.json",
            lambda d: d["real_gqa_qwen25_7b_8k"]["arms"]["gqa_res_int8"].__setitem__("host_l4_mib", 27.54),
            "Host RAM reduction check",
        )

    def test_v090_ruler_longbench_v2_table_and_receipt_mutations_fail(self) -> None:
        self._assert_readme_fails(
            "| **`Qwen4-35B-A3B · hkv_qwen4_l4`** | `64K` | **`86.5%`** | `50.0 / 100.0 / 100.0 / 87.5 / 95.0` |",
            "| **`Qwen4-35B-A3B · hkv_qwen4_l4`** | `64K` | **`99.5%`** | `50.0 / 100.0 / 100.0 / 87.5 / 95.0` |",
            "Table.V090.RulerLongBenchV2.row[3].col[2]",
        )
        self._assert_receipt_fails(
            "v090_ruler_longbench_v2_qwen4_35b.json",
            lambda d: d["models"][0]["arms"]["hkv_qwen4_l4"]["ruler"][0].__setitem__("score", 1.0),
            "regraded=",
        )
        self._assert_receipt_fails(
            "v090_ruler_longbench_v2_deepseek_v2_lite.json",
            lambda d: d["models"][0]["arms"]["hkv_v08_res_wht4"]["longbench_v2"][0].__setitem__("prediction", ""),
            "regraded extracted=",
        )


if __name__ == "__main__":
    unittest.main()
