"""PALIMPSEST Tomography Compiler: heterogeneous per-layer episodic slot allocation.

Reads frozen Phase-1/2a profiling receipts (`reports/head_profiles.json` and
`reports/fits_localsink.json`) and allocates a fixed total episodic slot budget
(default 28 * 128 = 3,584 slots -> exact 14.246 MiB fp32 / 7.123 MiB bf16 flat
X0 state) across layers proportionally to each layer's measured localsink+delta
fit excess and retrieval mass.

Zero test-set data is ever inspected by this compiler: both input receipts were
captured solely on the disjoint Phase-1 calibration mixture.
"""

from __future__ import annotations

import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parent.parent.parent / "reports"

DEFAULT_BUDGET = 28 * 128  # 3,584 slots -> exact same 14.2 MiB state as uniform K=128


def compile_slot_allocation(
    head_profiles_path: Path | None = None,
    fits_localsink_path: Path | None = None,
    budget: int = DEFAULT_BUDGET,
    ret_weight: float = 2.0,
    err_floor: float = 0.05,
    err_cap: float = 0.50,
    min_k: int = 16,
    max_k: int = 384,
    granularity: int = 16,
) -> dict:
    """Compile per-layer episodic store capacities K_l summing to <= budget.

    Returns dict with:
      - `k_per_layer`: list[int] of length n_layers
      - `total_slots`: sum(k_per_layer)
      - `budget`: budget
      - `layer_weights`: list[float]
      - `params`: compiler hyperparameters for provenance receipts
    """
    hp_path = head_profiles_path or (REPORTS / "head_profiles.json")
    fl_path = fits_localsink_path or (REPORTS / "fits_localsink.json")
    hp = json.loads(Path(hp_path).read_text())
    fl = json.loads(Path(fl_path).read_text())

    n_layers = int(hp["summary"]["n_layers"])
    ret_sum = [0.0] * n_layers
    for h in hp["heads"]:
        l = int(h["layer"])
        rm = float(h.get("retrieval_mass_synth", h.get("retrieval_mass", 0.0)))
        ret_sum[l] += rm

    weights = []
    for l in range(n_layers):
        errs = fl["layers"][str(l)]["delta_localsink"]
        exc = sum(min(err_cap, max(0.0, float(e) - err_floor)) for e in errs)
        weights.append(exc + ret_weight * ret_sum[l])

    tot_w = sum(weights)
    assert tot_w > 0, "Tomography weights sum to zero"
    ks = [
        max(min_k, min(max_k, int(round((budget * w / tot_w) / granularity)) * granularity))
        for w in weights
    ]
    while sum(ks) > budget:
        cands = [i for i in range(n_layers) if ks[i] - granularity >= min_k]
        idx = max(cands, key=lambda i: ks[i])
        ks[idx] -= granularity
    while sum(ks) + granularity <= budget:
        cands = [i for i in range(n_layers) if ks[i] + granularity <= max_k]
        if not cands:
            break
        idx = max(cands, key=lambda i: weights[i] / (ks[i] + granularity))
        ks[idx] += granularity

    return {
        "k_per_layer": ks,
        "total_slots": sum(ks),
        "budget": budget,
        "layer_weights": [round(w, 4) for w in weights],
        "params": {
            "ret_weight": ret_weight,
            "err_floor": err_floor,
            "err_cap": err_cap,
            "min_k": min_k,
            "max_k": max_k,
            "granularity": granularity,
            "head_profiles": str(hp_path.name),
            "fits_localsink": str(fl_path.name),
        },
    }


def load_slot_plan(spec: str | None, n_layers: int) -> list[int]:
    """Resolve a slot allocation spec:
      - None / 'uniform': [128] * n_layers
      - 'compiled' / 'compiled_bal': tomography-compiled ret_weight=2.0 (sum=3584)
      - 'compiled_ret': tomography-compiled ret_weight=4.0 (sum=3584)
      - path to JSON file containing 'k_per_layer'
    """
    if not spec or spec == "uniform":
        return [128] * n_layers
    if spec in ("compiled", "compiled_bal"):
        return compile_slot_allocation(ret_weight=2.0)["k_per_layer"]
    if spec == "compiled_ret":
        return compile_slot_allocation(ret_weight=4.0)["k_per_layer"]
    p = Path(spec)
    if p.exists():
        data = json.loads(p.read_text())
        ks = list(data["k_per_layer"])
        assert len(ks) == n_layers
        return ks
    raise ValueError(f"Unknown slot plan spec: {spec!r}")


def compile_kv_group_allocation(
    head_profiles_path: Path | None = None,
    fits_localsink_path: Path | None = None,
    n_kv: int = 2,
    total_group_slots: int = 16384,
    ret_weight: float = 4.0,
    err_floor: float = 0.05,
    err_cap: float = 0.50,
    min_k: int = 32,
    max_k: int = 3072,
    granularity: int = 16,
    power: float = 1.0,
) -> dict:
    """Compile heterogeneous per-(layer, kv_group) L2 capacities K_{l,g} summing to <= total_group_slots.

    Unlike layer-uniform allocation (which forces dead KV groups inside retrieval layers like
    L14 g=1 / L19 g=1 to burn half the slot budget), KV-group compilation concentrates capacity
    exclusively on retrieval-heavy KV groups identified by frozen Phase-1 tomography.
    """
    hp_path = head_profiles_path or (REPORTS / "head_profiles.json")
    fl_path = fits_localsink_path or (REPORTS / "fits_localsink.json")
    hp = json.loads(Path(hp_path).read_text())
    fl = json.loads(Path(fl_path).read_text()) if Path(fl_path).exists() else None

    n_layers = int(hp["summary"]["n_layers"])
    n_q = max(int(h["head"]) for h in hp["heads"]) + 1
    n_rep = n_q // n_kv
    if fl is not None:
        fl_layers = fl.get("layers", {})
        if len(fl_layers) != n_layers or len(fl_layers.get("0", {}).get("delta_localsink", [])) != n_q:
            fl = None

    ret = [[0.0] * n_kv for _ in range(n_layers)]
    for h in hp["heads"]:
        l = int(h["layer"])
        g = int(h["head"]) // n_rep
        ret[l][g] += float(h.get("retrieval_mass_synth", h.get("retrieval_mass", 0.0)))

    weights: list[float] = []
    for l in range(n_layers):
        errs = fl["layers"][str(l)]["delta_localsink"] if fl is not None else [0.0] * n_q
        for g in range(n_kv):
            exc = sum(
                min(err_cap, max(0.0, float(errs[g * n_rep + r]) - err_floor))
                for r in range(n_rep)
            )
            w = max(1e-4, exc + ret_weight * ret[l][g]) ** power
            weights.append(w)

    tot_w = sum(weights)
    n_groups = n_layers * n_kv
    ks = [
        max(min_k, min(max_k, int(round((total_group_slots * w / tot_w) / granularity)) * granularity))
        for w in weights
    ]
    while sum(ks) > total_group_slots:
        cands = [i for i in range(n_groups) if ks[i] - granularity >= min_k]
        if not cands:
            break
        idx = max(cands, key=lambda i: ks[i])
        ks[idx] -= granularity
    while sum(ks) + granularity <= total_group_slots:
        cands = [i for i in range(n_groups) if ks[i] + granularity <= max_k]
        if not cands:
            break
        idx = max(cands, key=lambda i: weights[i] / (ks[i] + granularity))
        ks[idx] += granularity

    k_grid = [[ks[l * n_kv + g] for g in range(n_kv)] for l in range(n_layers)]
    return {
        "k_per_group": k_grid,
        "total_group_slots": sum(ks),
        "budget_group_slots": total_group_slots,
        "n_layers": n_layers,
        "n_kv": n_kv,
        "weights": [[round(weights[l * n_kv + g], 4) for g in range(n_kv)] for l in range(n_layers)],
    }
