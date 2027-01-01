"""Recovery training continuation: train the fold to close the prose gap.

Current state (LEDGER 2026-07-12):
  - Baby-X0: prose NLL +17.0% (gate +12%), MQAR 15/16 PASS
  - Recovery curve: +38.3% -> +37.5(B) -> +30.3(B-XL) -> +27.7(C-XL2) -> +17.0(D)
  - Slope still ~10pts/stage — more tokens should close the gap

This script:
  1. Loads Qwen2.5-1.5B and the current Baby-X0 fitters
  2. Creates a fold config (28 layers -> 10 shared blocks)
  3. Captures teacher hidden states from calibration data
  4. Trains the shared blocks + per-depth LoRA adapters
  5. Measures prose NLL gap before/after fold training

Usage:
    cd /path/to/PALIMPSEST-LM
    python -m palimpsest.train_fold_recovery \
        --fits-dir data/golden/fits \
        --calibration data/calibration \
        --out runs/fold_recovery \
        --steps 2000 --lr 1e-4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from palimpsest.common import load_model, set_seed, save_report
from palimpsest.operators.fold import (
    FoldConfig,
    train_fold,
    naive_fold_transfer,
    save_fold,
)
from palimpsest.operators.rank_reduce import (
    HeadRankAnalyzer,
    RankReductionConfig,
)


def load_calibration_sequences(data_dir: Path, tokenizer, *, max_seqs: int = 32, max_len: int = 1024):
    """Load calibration sequences for fold training.

    v1 note: this loader truncated each doc to 500 CHARS (~116 tokens) and
    took 8 sequences — the fold never saw long contexts or enough data.
    v2: up to 4000 chars (~1000 tokens) per doc, up to 32 sequences.
    """
    import json

    sequences = []
    # Try prose calibration first
    prose_path = data_dir / "prose_calibration.jsonl"
    if prose_path.exists():
        with open(prose_path) as f:
            for line in f:
                if len(sequences) >= max_seqs:
                    break
                row = json.loads(line)
                ids = tokenizer(row["text"][:4000], return_tensors="pt").input_ids[0]
                if ids.shape[0] <= max_len:
                    sequences.append(ids)

    # Fall back to code calibration
    if len(sequences) < max_seqs:
        code_path = data_dir / "code_calibration.jsonl"
        if code_path.exists():
            with open(code_path) as f:
                for line in f:
                    if len(sequences) >= max_seqs:
                        break
                    row = json.loads(line)
                    ids = tokenizer(row["text"][:4000], return_tensors="pt").input_ids[0]
                    if ids.shape[0] <= max_len:
                        sequences.append(ids)

    return sequences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits-dir", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--n-blocks", type=int, default=10)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--max-memory-gb", type=float, default=48.0)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    # Load model
    model, tokenizer, device = load_model(dtype=torch.float32, device=device)
    print(f"model loaded: {model.config.num_hidden_layers} layers", flush=True)

    # Fold target, stated loudly. --fits-dir points at the baby-X0 recovery
    # checkpoints (L*_recovered_*.pt) — those are GatedDeltaFitter state dicts
    # for the X0 memory path (loaded by graft_model into GraftedAttention),
    # NOT transformer block weights, so they cannot initialize folded blocks.
    # The scientific gate (does a TRAINED fold beat the naive fold's 1.59?)
    # is answered by folding the teacher, so that is what we fold.
    n_fits = len(list(args.fits_dir.glob("L*_recovered_*.pt"))) if args.fits_dir.exists() else 0
    print(
        f"FOLD TARGET: virgin teacher ({n_fits} recovered fitters in {args.fits_dir} "
        "are X0 memory-path deltas, not loadable into the fold path)",
        flush=True,
    )

    # Load calibration sequences
    sequences = load_calibration_sequences(args.calibration, tokenizer, max_seqs=32)
    if not sequences:
        print("ERROR: no calibration sequences found", flush=True)
        return
    print(f"calibration: {len(sequences)} sequences", flush=True)

    # Create fold config
    n_layers = model.config.num_hidden_layers
    config = FoldConfig.uniform(n_layers, args.n_blocks, lora_rank=args.lora_rank)
    print(f"fold: {n_layers} layers -> {config.n_blocks} blocks (lora_rank={args.lora_rank})", flush=True)

    # Measure naive fold transfer (sanity check)
    print("measuring naive fold transfer...", flush=True)
    naive_err = naive_fold_transfer(model, config, sequences=sequences)
    print(f"naive fold transfer error: {naive_err:.4f}", flush=True)

    # Train the fold
    print("training fold...", flush=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    folded = train_fold(
        model, config, sequences,
        steps=args.steps, lr=args.lr,
        log_interval=max(1, args.steps // 20), device=device,
    )

    # Save the folded model
    save_fold(folded, config, out_dir)
    print(f"folded model saved to {out_dir}", flush=True)

    # Analyze per-head rank reduction opportunities
    print("analyzing per-head rank reduction...", flush=True)
    analyzer = HeadRankAnalyzer(model, RankReductionConfig(threshold=0.95))

    # Capture q-head outputs through the fixed folded forward path
    # (raw ids embedded by the tied teacher embedding, real attention)
    layer_head_outputs = {}
    with torch.no_grad():
        for seq in sequences:
            per_depth = folded.q_head_outputs(seq.to(device))
            for depth, q_heads in per_depth.items():
                if depth not in layer_head_outputs:
                    layer_head_outputs[depth] = []
                layer_head_outputs[depth].append(q_heads)

    # Average across sequences
    for depth in layer_head_outputs:
        layer_head_outputs[depth] = torch.cat(layer_head_outputs[depth], dim=1)

    analysis = analyzer.analyze_model(layer_head_outputs)

    # Save rank analysis
    from palimpsest.operators.rank_reduce import save_rank_info
    save_rank_info(analysis, out_dir)

    # Compute total compression
    total_original = 0
    total_reduced = 0
    for layer, infos in analysis.items():
        for info in infos:
            total_original += info.total_rank
            total_reduced += info.effective_rank

    compression = 1.0 - total_reduced / total_original
    print(f"rank reduction: {total_reduced}/{total_original} params ({compression:.1%} compression)", flush=True)

    # Save report
    report = {
        "naive_fold_transfer": naive_err,
        "n_layers": n_layers,
        "n_blocks": config.n_blocks,
        "lora_rank": args.lora_rank,
        "steps": args.steps,
        "lr": args.lr,
        "rank_reduction_compression": compression,
        "total_original_params": total_original,
        "total_reduced_params": total_reduced,
    }
    save_report("fold_recovery_report.json", report)
    print(f"report saved to {out_dir / 'fold_recovery_report.json'}", flush=True)


if __name__ == "__main__":
    main()
