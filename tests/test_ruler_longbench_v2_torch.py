"""End-to-end tests for PyTorch CUDA/ROCm/CPU backend in scripts/58_bench_ruler_longbench_v2.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _load_bench58():
    path = Path(__file__).resolve().parent.parent / "scripts" / "58_bench_ruler_longbench_v2.py"
    spec = importlib.util.spec_from_file_location("bench58_ruler_lb2", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_verify_receipts():
    path = Path(__file__).resolve().parent.parent / "scripts" / "verify_receipts.py"
    spec = importlib.util.spec_from_file_location("verify_receipts_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _TinyByteTokenizer:
    """Deterministic lightweight tokenizer for fast offline RULER/LongBench v2 tests."""

    eos_token_id = 0
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        raw = text.encode("utf-8", errors="ignore")
        # Map bytes into [1..256] so 0 stays reserved as EOS
        return [b + 1 for b in raw[:2048]] or [65]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        bs = bytes(((i - 1) & 0xFF) for i in ids if i > 0)
        return bs.decode("utf-8", errors="ignore")


def _make_tiny_deepseek_v3() -> Any:
    torch.manual_seed(5800)
    cfg = transformers.DeepseekV3Config(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        vocab_size=300,
        max_position_embeddings=4096,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=2,
        rope_interleave=True,
        _attn_implementation="eager",
    )
    return transformers.DeepseekV3ForCausalLM(cfg).eval()


@pytest.mark.parametrize(
    "device_arg",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA/ROCm GPU available"),
        ),
    ],
)
def test_bench58_torch_mla_backend_end_to_end_and_receipt_integrity(device_arg: str) -> None:
    bench58 = _load_bench58()
    vr = _load_verify_receipts()

    model = _make_tiny_deepseek_v3()
    tok = _TinyByteTokenizer()
    lb2_item = {
        "_id": "synthetic-lb2-0",
        "domain": "Code Repository Understanding",
        "difficulty": "easy",
        "prompt": bench58.format_longbench_v2_prompt(
            {
                "context": "Alpha protocol specifies key 42 in module core.py.",
                "question": "Which key is specified?",
                "choice_A": "10",
                "choice_B": "42",
                "choice_C": "99",
                "choice_D": "0",
            }
        ),
        "gold": "B",
    }

    res = bench58.run_model_suite_torch(
        "synthetic/DeepseekV3-tiny",
        suite="both",
        ruler_lengths=[512],
        ruler_tasks=["niah_multikey_2"],
        ruler_samples=1,
        lb2_samples_per_domain=1,
        lb2_min_tokens=64,
        lb2_max_tokens=1024,
        arms=["stock_full_kv", "hkv_drop_int8", "hkv_v08_res_int8", "hkv_v08_res_wht4"],
        hot_window=64,
        refresh_interval=8,
        device_arg=device_arg,
        dtype_arg="float32",
        q_chunk=256,
        prefill_mode="layerwise",
        model_override=model,
        tokenizer_override=tok,
        lb2_items_override=[lb2_item],
    )

    assert res["family"] == "torch_mla"
    assert res["hardware"]["backend"] == "torch"
    assert set(res["arms"].keys()) == {
        "stock_full_kv",
        "hkv_drop_int8",
        "hkv_v08_res_int8",
        "hkv_v08_res_wht4",
    }
    if device_arg == "cuda":
        assert "gpu_name" in res["hardware"]

    # Every HKV arm must compress active GPU KV vs stock and keep host RAM strictly O(1) (< B=16 tail)
    stock_rsum = res["arms"]["stock_full_kv"]["ruler_summary"]["512"]
    stock_kv = stock_rsum["mean_gpu_kv_mib"]
    if device_arg == "cpu":
        assert stock_rsum["max_peak_gpu_gib"] is None
    else:
        assert isinstance(stock_rsum["max_peak_gpu_gib"], float) and stock_rsum["max_peak_gpu_gib"] > 0.0
    for hkv_arm in ("hkv_drop_int8", "hkv_v08_res_int8", "hkv_v08_res_wht4"):
        rsum = res["arms"][hkv_arm]["ruler_summary"]["512"]
        assert rsum["mean_l4_host_mib"] < 0.05
        assert rsum["mean_l4_nvme_mib"] > 0.0
        assert rsum["mean_gpu_kv_mib"] < stock_kv

    # Confirm the generated receipt satisfies verify_receipts._verify_v090_receipt_integrity
    errors: list[str] = []

    def _check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    vr._verify_v090_receipt_integrity(_check, {"models": [res]}, f"torch_{device_arg}")
    assert errors == [], f"Receipt integrity errors: {errors}"


def test_bench58_torch_cli_validation_and_immediate_eos(tmp_path: Path) -> None:
    """Verify Torch CLI defaults/arm rejection, explicit trust_remote_code, and immediate-EOS decode_tps == 0."""
    import json
    import shutil
    import subprocess
    import sys

    bench58 = _load_bench58()
    vr = _load_verify_receipts()
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "58_bench_ruler_longbench_v2.py"

    # 1. --backend torch without --models must fail upfront (never inherit an MLX checkpoint)
    proc_no_model = subprocess.run(
        [sys.executable, str(script_path), "--backend", "torch"],
        capture_output=True,
        text=True,
    )
    assert proc_no_model.returncode != 0
    assert "--models" in proc_no_model.stderr

    # 2. Unsupported arm rejected upfront before loading any model
    proc_bad_arm = subprocess.run(
        [sys.executable, str(script_path), "--backend", "torch", "--models", "unused/model", "--arms", "streaming_llm"],
        capture_output=True,
        text=True,
    )
    assert proc_bad_arm.returncode != 0
    assert "streaming_llm" in proc_bad_arm.stderr

    with pytest.raises(ValueError, match="streaming_llm"):
        bench58.run_model_suite_torch(
            "unused/model",
            suite="ruler",
            ruler_lengths=[512],
            ruler_tasks=["niah_multikey_2"],
            ruler_samples=1,
            lb2_samples_per_domain=1,
            lb2_min_tokens=64,
            lb2_max_tokens=512,
            arms=["streaming_llm"],
            hot_window=64,
            refresh_interval=8,
            device_arg="cpu",
            dtype_arg="float32",
        )

    # 3. Immediate EOS on prefill token must count 0 timed decode steps and report decode_tps == 0.0
    model = _make_tiny_deepseek_v3()
    tok = _TinyByteTokenizer()
    # Force every predicted token to match eos_token_id by marking all vocab tokens as EOS
    tok.eos_token_ids = list(range(300))
    out = bench58._greedy_generate_torch(
        model,
        tok,
        "Short prompt for immediate EOS check.",
        arm_kind="stock",
        arm_cfg={"q_chunk": 64},
        max_new_tokens=16,
        nvme_dir=tmp_path,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert out["gen_tokens"] == 1
    assert out["decode_steps"] == 0
    assert out["decode_tps"] == 0.0
    assert out["peak_gpu_gib_available"] is False
    assert out["peak_gpu_gib"] is None

    # 4. Mutating an individual ROCm HF E2E subcheck while keeping all_passed=True must fail verify_receipts
    repo_root = Path(__file__).resolve().parent.parent
    tmp_repo = tmp_path / "repo_copy"
    shutil.copytree(repo_root / "reports", tmp_repo / "reports")
    shutil.copy2(repo_root / "README.md", tmp_repo / "README.md")
    rocm_p = tmp_repo / "reports" / "phase12_v050_hf_torch_mla_rocm_e2e_receipt.json"
    rocm_data = json.loads(rocm_p.read_text(encoding="utf-8"))
    # Mutate underlying measurements while keeping all_passed=True and all subcheck passed=True
    rocm_data["check_1_short_context_parity"]["prefill_max_abs_logit_diff"] = 1.0
    rocm_data["check_2_long_context_compression"]["hkv_gpu_kv_bytes"] = (
        2 * int(rocm_data["check_2_long_context_compression"]["stock_kv_bytes"])
    )
    assert rocm_data["all_passed"] is True
    rocm_p.write_text(json.dumps(rocm_data), encoding="utf-8")
    failures = vr.verify_all(tmp_repo)
    assert any("ROCm" in f and "prefill_max_abs_logit_diff" in f for f in failures), failures
    assert any("ROCm" in f and "check_2 compression" in f for f in failures), failures
