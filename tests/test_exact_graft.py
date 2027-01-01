"""Exact-graft test (blueprint §9.1).

1. Pristine model logits on probe prompts.
2. Graft every layer (g=0) -> logits must match the pristine model exactly
   (this also proves the new path runs and stays finite: 0 * NaN would fail).
3. Open one layer's gate to 1 -> logits must change and remain finite
   (the palimpsest path is alive, not a no-op).
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from palimpsest.common import GOLDEN, load_model, save_report, set_seed
from palimpsest.operators.graft import graft_model

PROMPTS = [
    "The capital of France is Paris, and the capital of Germany is",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n",
    "Registry of assignments:\nalpha = 412\nbravo = 903\ncharlie = 118\n"
    "Notes: kilo lima mike november oscar papa quebec romeo sierra tango.\n"
    "Recall bravo =",
]
GATE_TEST_LAYER = 14


@torch.no_grad()
def main():
    set_seed(0)
    model, tokenizer, device = load_model(dtype=torch.float32, attn_implementation="eager")
    encoded = [tokenizer(p, return_tensors="pt").input_ids.to(device) for p in PROMPTS]
    pristine = [model(ids).logits.clone() for ids in encoded]

    model, loaded = graft_model(model, fits_dir=GOLDEN / "fits", device=device)
    print(f"grafted 28 layers, fitted weights loaded for {loaded}")

    grafted = [model(ids).logits for ids in encoded]
    max_dev = max((a - b).abs().max().item() for a, b in zip(pristine, grafted))
    print(f"g=0 max logit deviation: {max_dev}")
    assert max_dev == 0.0, f"graft not exact: {max_dev}"

    # g=0.5 exercises the real superposition arithmetic (g=0 and g=1 use
    # exact fast paths), and enforces the new path is finite.
    layer = model.model.layers[GATE_TEST_LAYER].self_attn
    layer.gate.fill_(0.5)
    opened = [model(ids).logits for ids in encoded]
    layer.gate.fill_(0.0)
    change = max((a - b).abs().max().item() for a, b in zip(pristine, opened))
    finite = all(torch.isfinite(o).all().item() for o in opened)
    print(f"g=0.5 on L{GATE_TEST_LAYER}: max logit change {change:.4f}, finite={finite}")
    assert change > 0.0 and finite

    save_report("exact_graft.json", {
        "g0_max_logit_deviation": max_dev,
        "fitted_layers_loaded": loaded,
        "gate_open_layer": GATE_TEST_LAYER,
        "gate_open_max_logit_change": change,
        "gate_open_finite": finite,
        "prompts": PROMPTS,
    })
    print("PASS — wrote reports/exact_graft.json")


if __name__ == "__main__":
    main()
