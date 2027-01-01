"""Tests for GPTQ int4 quantization (operators/gptq.py)."""

import pytest

torch = pytest.importorskip("torch")

from palimpsest.common import set_seed
from palimpsest.operators.gptq import (
    DAMPING,
    GROUP,
    gptq_quantize_linear,
    hessian_capture,
    int4_group_fakequant,
    int4_group_stored_bits,
    quantize_model,
)


def _script23_fakequant(w, group=GROUP):
    """Verbatim replica of scripts/23_int4_receipt.py:int4_group_fakequant —
    the byte-math and quantizer reference the receipt compares against."""
    out, inf = w.shape
    pad = (-inf) % group
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    wg = w.reshape(out, -1, group)
    wmin = wg.amin(-1, keepdim=True)
    wmax = wg.amax(-1, keepdim=True)
    qmax = 2 ** 4 - 1
    scale = (wmax - wmin).clamp(min=1e-8) / qmax
    zero = (-wmin / scale).round()
    q = (wg / scale + zero).round().clamp(0, qmax)
    deq = (q - zero) * scale
    deq = deq.reshape(out, -1)[:, :inf]
    n_groups = wg.shape[1]
    stored_bits = out * (inf * 4 + n_groups * 2 * 16)
    return deq.to(w.dtype), stored_bits


def test_gptq_beats_rtn_correlated():
    """The point of GPTQ: on correlated inputs it must reconstruct the layer
    OUTPUT better than RTN — mean squared (W_deq - W) @ X^T is the OBQ
    objective GPTQ minimizes. (Raw weight MSE is NOT the right success
    metric: RTN is the elementwise-nearest grid point on a fixed grid, so it
    is weight-L2-optimal by construction; GPTQ deliberately trades weight
    error into directions the Hessian says do not reach the output. We only
    assert GPTQ's weight error stays the same order as RTN's.)"""
    set_seed(0)
    inf, out, n = 256, 64, 4096
    C = torch.randn(inf, inf) / inf ** 0.5  # random mixing -> correlated X
    X = torch.randn(n, inf) @ C
    W = torch.randn(out, inf) / inf ** 0.5
    H = 2.0 * X.T @ X

    lin = torch.nn.Linear(inf, out, bias=False)
    lin.weight.data = W.clone()
    deq_g, _ = gptq_quantize_linear(lin, H, group=GROUP, damping=DAMPING)
    deq_r, _ = int4_group_fakequant(W.clone(), group=GROUP)

    aerr_g = float((((deq_g - W) @ X.T) ** 2).mean())
    aerr_r = float((((deq_r - W) @ X.T) ** 2).mean())
    assert aerr_g < aerr_r, f"output MSE: gptq {aerr_g} !< rtn {aerr_r}"

    werr_g = float(((deq_g - W) ** 2).mean())
    werr_r = float(((deq_r - W) ** 2).mean())
    assert werr_g < 3.0 * werr_r, f"weight MSE blew up: gptq {werr_g} vs rtn {werr_r}"


def test_gptq_equals_rtn_for_diagonal_hessian():
    """Sharp correctness check: with a diagonal Hessian there is no
    cross-column information, so the OBQ compensation is identically zero
    and GPTQ must reduce to RTN bitwise."""
    set_seed(0)
    inf, out = 256, 64
    W = torch.randn(out, inf)
    H = torch.diag(torch.rand(inf) + 0.5)
    lin = torch.nn.Linear(inf, out, bias=False)
    lin.weight.data = W.clone()
    deq_g, _ = gptq_quantize_linear(lin, H)
    deq_r, _ = int4_group_fakequant(W.clone())
    assert torch.equal(deq_g, deq_r)


def test_shapes_and_finiteness_real_linear():
    """In-place replacement, correct shape, finite output; in=100 exercises
    the group-padding path (100 -> 128)."""
    set_seed(0)
    lin = torch.nn.Linear(100, 48, bias=True)
    W0 = lin.weight.data.clone()
    B0 = lin.bias.data.clone()
    X = torch.randn(512, 100)
    H = 2.0 * X.T @ X
    deq, stored = gptq_quantize_linear(lin, H, group=GROUP)
    assert deq.shape == W0.shape
    assert deq.data_ptr() == lin.weight.data.data_ptr()  # replaced in place
    assert torch.isfinite(lin.weight.data).all()
    assert torch.equal(lin.bias.data, B0)  # bias untouched
    assert stored == int4_group_stored_bits(48, 100, GROUP)
    assert float(((deq - W0) ** 2).mean()) > 0  # actually quantized


def test_byte_tally_matches_script23():
    """Same W -> same dequant and same stored-bits formula as script 23."""
    set_seed(0)
    for out, inf in ((48, 100), (64, 256), (16, 128), (33, 129)):
        w = torch.randn(out, inf)
        deq_ref, bits_ref = _script23_fakequant(w.clone())
        deq_ours, bits_ours = int4_group_fakequant(w.clone())
        assert torch.equal(deq_ref, deq_ours)
        assert bits_ref == bits_ours == int4_group_stored_bits(out, inf, GROUP)


def test_tiny_qwen2_integration():
    """Tiny Qwen2 (4 layers, hidden 64, GQA 4/2): capture Hessians on random
    tokens, GPTQ-quantize the whole model, forward still runs, logits finite."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    set_seed(0)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    seqs = [torch.randint(0, 128, (48,)) for _ in range(3)]

    hessians = hessian_capture(model, seqs, torch.device("cpu"))
    # 4 layers x (q,k,v,o,gate,up,down) + lm_head
    assert len(hessians) == 4 * 7 + 1
    for name, H in hessians.items():
        assert H.shape[0] == H.shape[1]
        assert torch.isfinite(H).all()
        assert (torch.diagonal(H) > 0).all()

    orig_bits, q_bits = quantize_model(model, hessians)
    assert hessians == {}  # popped as consumed
    assert orig_bits > q_bits
    ratio = orig_bits / q_bits
    assert 3.0 < ratio < 4.0  # int4 + fp16 scale/zero overhead vs bf16

    ids = torch.randint(0, 128, (1, 24))
    out = model(ids)
    assert out.logits.shape == (1, 24, 128)
    assert torch.isfinite(out.logits).all()
