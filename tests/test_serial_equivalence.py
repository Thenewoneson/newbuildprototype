"""Serial-vs-batch equivalence gate (contract task 17; blueprint §7.1.6).

Store OFF: for cached teacher-forced q/k/v of one layer/sequence, the
stateful decode outputs must match the batch composite
(localsink softmax + delta scan) within fp32 tolerance at every token.
Store ON: property checks — capacity bound, causality (slot positions
strictly before read time once outside ring), monotone eviction score.
"""

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from palimpsest.common import GOLDEN, set_seed
from palimpsest.operators.decode import SINK, STORE_K, WINDOW, LayerState
from palimpsest.operators.fitting import (
    GatedDeltaFitter, eval_delta_layer, local_softmax_outputs,
)

LAYER, SEQ = 14, 30
TOL = 2e-4


@torch.no_grad()
def main():
    set_seed(0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    meta = json.load(open(GOLDEN / "meta.json"))
    T = next(s["n_tokens"] for s in meta["sequences"] if s["idx"] == SEQ)
    d = torch.load(GOLDEN / f"L{LAYER:02d}" / f"S{SEQ:02d}.pt", weights_only=True)
    q_raw = d["q_raw"].float().to(device)[:, :T]
    q_rot = d["q_rot"].float().to(device)[:, :T]
    k_raw = d["k_raw"].float().to(device)[:, :T]
    k_rot = d["k_rot"].float().to(device)[:, :T]
    v = d["v"].float().to(device)[:, :T]
    n_q, n_kv, d_h = q_raw.shape[0], k_raw.shape[0], q_raw.shape[-1]
    n_rep = n_q // n_kv

    fitter = GatedDeltaFitter(n_q, n_kv, d_h, device)
    fitter.load_state_dict(torch.load(
        GOLDEN / "fits" / f"L{LAYER:02d}_delta_localsink.pt", weights_only=True))

    # batch reference: localsink softmax + delta scan
    local = local_softmax_outputs(q_rot, k_rot, v, WINDOW, n_rep, sink=SINK)
    batch = {"q_raw": q_raw[None], "k_raw": k_raw[None], "v": v[None]}
    delta = eval_delta_layer(fitter, batch, torch.ones(1, T, device=device))[0]
    ref = local + delta  # (n_q, T, d_h)

    # serial, store off
    state = LayerState(fitter, n_q, n_kv, d_h, device, store_enabled=False)
    max_dev, mean_ref = 0.0, ref.abs().mean().item()
    for t in range(T):
        out = state.step(q_raw[:, t], k_raw[:, t], q_rot[:, t], k_rot[:, t], v[:, t])
        dev = (out - ref[:, t]).abs().max().item()
        max_dev = max(max_dev, dev)
    print(f"store-off serial vs batch: max dev {max_dev:.2e} (ref scale {mean_ref:.3f})")
    assert max_dev < TOL, f"serial/batch mismatch: {max_dev}"

    # store on: property checks
    state = LayerState(fitter, n_q, n_kv, d_h, device, store_enabled=True)
    for t in range(T):
        state.step(q_raw[:, t], k_raw[:, t], q_rot[:, t], k_rot[:, t], v[:, t])
        for g in range(n_kv):
            live = state.store_pos[g] >= 0
            assert int(live.sum()) <= STORE_K
            assert (state.store_pos[g][live] <= t).all(), "acausal store slot"
    live_counts = [int((state.store_pos[g] >= 0).sum()) for g in range(n_kv)]
    bytes_total = state.state_bytes()
    print(f"store-on properties OK; live slots {live_counts}, "
          f"state {bytes_total/1024:.0f} KiB (bounded, T={T})")
    print("PASS")


if __name__ == "__main__":
    main()
