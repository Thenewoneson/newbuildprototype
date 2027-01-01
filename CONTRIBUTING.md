# Contributing to HorizonKV

Thanks for contributing to HorizonKV. This guide covers local development setup,
the test suite layout, receipt verification rules, and cross-platform coding
conventions.

## Development setup

HorizonKV targets Python 3.10+. Apple Silicon dependencies (`mlx`, `mlx-lm`)
are gated to `sys_platform == 'darwin' and platform_machine == 'arm64'` in
`pyproject.toml`, so a plain editable install works on Linux and Windows:

```bash
git clone https://github.com/ashhart/HKV.git
cd HKV
python -m pip install -e ".[dev]"
```

Optional extras and toolchains:

| Extra / Tool | Installs | Needed for |
|---|---|---|
| `dev` | `pytest`, `cryptography` | Running the test suite and `encrypt_l4=True` tests |
| `cuda` | `torch` | The PyTorch/CUDA MLA backend, HIP/CUDA FlashDecode tests, and benchmarks |
| `crypto` | `cryptography` | AES-256-GCM L4 block encryption and pure-Python fallback |
| Zig `0.17+` *(optional)* | `zig` binary on `PATH` | Native SIMD, parallel `pread`, and Zig `Aes256Gcm` (`horizonkv/_native/hkv_native.zig`); set `HKV_DISABLE_NATIVE=1` to force the pure-Python path |

On Windows, see [`WINDOWS.md`](WINDOWS.md) for verified install steps, ignored
POSIX-only tests, and the CUDA benchmark command.

On AMD ROCm, compiling the native HIP extension (`horizonkv/csrc/flash_decode_int8.cu`)
via `torch.utils.cpp_extension` requires a full ROCm installation (device bitcode
plus Thrust headers), `ninja` on `PATH`, and `PYTORCH_ROCM_ARCH=<gfx...>` (for
example `gfx1151` or `gfx1201`). Pip-only `rocm-sdk` wheels omit `<thrust/complex.h>`
and place `amdgcn/bitcode` at a non-standard path, so they cannot JIT-build the
native HIP kernel out of the box (though Python/PyTorch ROCm benchmarks such as
`scripts/53_bench_hf_torch_mla_e2e.py` still run).

## Running the tests

```bash
python -m pytest tests/ -q
HKV_DISABLE_NATIVE=1 python -m pytest tests/ -q
```

The suite is organized by backend and concern:

| Test file | Covers |
|---|---|
| `test_qbox.py` | QBox upper-bound math, packed int8 parity, MLA and GQA candidate selectors, `ClusteredBallBoxIndex` |
| `test_torch_mla.py` | PyTorch/CUDA MLA backend: absorbed-MLA parity, NVMe L4 `.mla.box`/`.mla.sbox`, needle recall, session save/resume |
| `test_native.py` | Shared pure-Zig native core parity (`Aes256Gcm`, parallel `pread`, SIMD box scoring, fallback when disabled) |
| `test_direct_io.py` | Standalone Linux `O_DIRECT` `DirectIOFile` and `AsyncDirectPrefetcher` (auto-skips without POSIX `pread`/`pwrite`) |
| `test_flash_decode_cuda.py` | Portable HIP/CUDA Split-K INT8 GQA FlashDecode kernel (`head_dim in {64, 128, 256}`) and CPU float32 fallback |
| `test_qwen4_handoff_writer.py` | Zero-MLX streaming Qwen4 v2 handoff writer, encrypted `.idx` pages, and MLX round-trip parity |
| `test_ruler_longbench_v2_torch.py` | PyTorch CUDA/ROCm/CPU backend for `scripts/58_bench_ruler_longbench_v2.py` |
| `test_zipback.py` | Bit-exact BF16 LUT-12 codec (all 65,536 patterns) and `ZipBackHostTier` write-back accounting |
| `test_horizonkv_universal.py` | `attach()`, GQA / Qwen3.5 / MLA / Qwen4 cache protocol, dropped-KV accounting |
| `test_mlx_x0.py`, `test_x0_prefill.py` | Apple Silicon MLX engine paths (require `mlx`) |
| `test_crypto.py` | AES-256-GCM L4 encryption, tamper rejection, crypto-shredding, and CLI sitehook |
| `test_vllm_connector.py` | vLLM v1 connector contract (requires `torch`; skips live vLLM if absent) |
| `test_audit_regressions.py` | Audit-regression guards (imports POSIX-only modules) |
| `test_verify_receipts.py` | Cell-by-cell README table and receipt mutation tests |
| `test_exact_graft.py`, `test_fold.py`, `test_gptq.py`, `test_stageH.py`, `test_serial_equivalence.py` | Graft, fold, quantization, and serialization-equivalence invariants |

Notes:

- Tests that require `mlx`, CUDA/ROCm GPUs, Zig, or vLLM skip cleanly on
  machines without them.
- `test_audit_regressions.py` and `test_vllm_connector.py` transitively import
  POSIX-only modules; on Windows run the suite with
  `--ignore=tests/test_audit_regressions.py --ignore=tests/test_vllm_connector.py`.
- Float32 parity assertions allow x86_64 BLAS reduction-order differences
  (`rtol=1e-5, atol=1e-4`); float64 parity stays exact (`< 1e-11`).

## Receipts and benchmarks

Every benchmark number published in `README.md` must resolve to a JSON receipt
in [`reports/`](reports/), checked cell-by-cell by
[`scripts/verify_receipts.py`](scripts/verify_receipts.py):

```bash
python scripts/verify_receipts.py
```

If you add or change a benchmark:

1. Run the benchmark script (for example `scripts/bench_cuda_mla.py`) with
   `--out reports/<name>.json`.
2. Reference the receipt from the README benchmark table and update
   `scripts/verify_receipts.py` plus `tests/test_verify_receipts.py`.
3. Run `python scripts/verify_receipts.py` and `pytest tests/test_verify_receipts.py`
   before opening the PR.
4. Record the hardware, OS, GPU architecture, and software versions in the
   receipt and PR description so receipts from different machines stay
   comparable.

Synthetic microbenchmarks (such as the absorbed-MLA lookup receipts) must keep
their scope note: they validate indexing, storage layout, cold open, and
retrieval plumbing, not end-to-end LLM accuracy or serving latency.

## Conventions

- **Platform-gated imports.** Do not import POSIX-only modules (`fcntl`,
  `resource`) or `mlx` at module top level on cross-platform paths; gate them
  by platform or behind `pytest.importorskip`.
- **Binary file I/O.** Any `os.open` on NVMe/session files must carry
  `O_BINARY` on Windows (text mode truncates at `0x1A`). Never emulate
  `pread`/`pwrite` with `os.dup` + `os.lseek`, because a duplicated Windows
  handle shares the file offset and races under the NVMe thread pool. Follow
  the `_open_tracked` / `_close_tracked` pattern in `horizonkv/torch_mla.py`.
- **Numerical tolerances.** Float32 comparisons should use `rtol` + `atol`
  bounds (BLAS reduction order varies by platform); float64 comparisons may
  stay exact.
- **Keep the hot path clean.** Read-only accounting and stats helpers must not
  add state or work to `forward_chunk()` or decode hot paths.

## Opening a pull request

- Keep one concern per PR. Separate code fixes, receipts, and docs where
  possible so reviews stay small and fast.
- Reference the issue you address (`Fixes #N`) in the PR description.
- Include your verification environment (OS, Python, torch/CUDA/ROCm versions,
  GPU or Apple Silicon model) and the exact test or benchmark commands you ran.
- If your change affects a published README number, update the receipt and run
  `python scripts/verify_receipts.py`.

## Questions

Open an issue for bugs, feature requests, or questions about a receipt's
methodology. For security issues, follow [`SECURITY.md`](SECURITY.md) instead
of opening a public issue.
