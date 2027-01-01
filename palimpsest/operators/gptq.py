"""GPTQ: calibrated one-shot int4 weight quantization (Frantar et al., 2022).

Layerwise Optimal Brain Quantization: each Linear's weight W (out, in) is
quantized column by column; after each column is rounded, the not-yet-
quantized columns are updated to compensate the introduced error, using the
Cholesky factor of the inverse input Hessian H = 2 * sum(X^T X) captured
from calibration data. Columns are processed in natural order (no
activation-order permutation): act-order can buy a little extra accuracy
but complicates the group mapping and changes nothing about the stored
format, so we keep the simpler canonical order. Quantization groups are
contiguous 128-wide blocks along in-features, processed as OBQ blocks;
per-group asymmetric int4 params (min/max, fp16 scale + fp16 zero) are
computed from the current, already-compensated block weights — identical
semantics to scripts/23_int4_receipt.py's int4_group_fakequant, so the
byte tally matches the RTN receipt exactly.

Target set and byte conventions mirror script 23 (backbone q/k/v/o,
gate/up/down + lm_head; orig_bits = numel * 16 vs the bf16 baseline).
"""

import re

import torch

GROUP = 128
BITS = 4
DAMPING = 0.01  # lambda, as a fraction of mean(diag(H)) — GPTQ default
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
           "down_proj")


def _is_quant_target(name):
    """Same module-name rule as scripts/23_int4_receipt.py."""
    return any(t in name for t in TARGETS) or name.endswith("lm_head")


def int4_group_stored_bits(out, inf, group=GROUP):
    """Stored bits for an (out, inf) int4 tensor: 4b/weight + fp16 scale +
    fp16 zero per group. Same formula as script 23 (groups padded up)."""
    n_groups = -(-inf // group)
    return out * (inf * BITS + n_groups * 2 * 16)


@torch.no_grad()
def int4_group_fakequant(w, group=GROUP):
    """RTN baseline, verbatim from scripts/23_int4_receipt.py (kept here so
    tests/smoke compare GPTQ against the exact same quantizer math)."""
    out, inf = w.shape
    pad = (-inf) % group
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    wg = w.reshape(out, -1, group)
    wmin = wg.amin(-1, keepdim=True)
    wmax = wg.amax(-1, keepdim=True)
    qmax = 2 ** BITS - 1
    scale = (wmax - wmin).clamp(min=1e-8) / qmax
    zero = (-wmin / scale).round()
    q = (wg / scale + zero).round().clamp(0, qmax)
    deq = (q - zero) * scale
    deq = deq.reshape(out, -1)[:, :inf]
    n_groups = wg.shape[1]
    stored_bits = out * (inf * BITS + n_groups * 2 * 16)
    return deq.to(w.dtype), stored_bits


@torch.no_grad()
def hessian_capture(model, sequences, device, one_pass: bool = False):
    """Capture H = 2 * sum(X^T X) for every quantization-target Linear.

    sequences: list of token-id tensors ((T,) or (1, T)); each is run as a
    single full-length forward with use_cache=False. For the grafted model
    that means past_key_values=None, so gate==1 layers take the converted
    (palimpsest) path and o_proj's hook sees exactly the input the X0 path
    feeds it. Returns {module_name: H} with H on CPU fp32.

    When one_pass=False (default, 24 GB Macs), hooks one layer at a time.
    When one_pass=True (high-RAM machines), hooks all layers at once and
    accumulates directly onto CPU fp32 (~29x faster, identical Hessians).
    """
    device = torch.device(device)
    targets = {name: mod for name, mod in model.named_modules()
               if isinstance(mod, torch.nn.Linear) and _is_quant_target(name)}
    groups = {}
    for name in targets:
        m = re.match(r"^(.*layers\.\d+)\.", name)
        groups.setdefault(m.group(1) if m else name, []).append(name)

    def sort_key(key):
        m = re.search(r"layers\.(\d+)$", key)
        return (0, int(m.group(1))) if m else (1, 0)

    seqs = []
    for s in sequences:
        s = torch.as_tensor(s, dtype=torch.long)
        seqs.append((s[None] if s.dim() == 1 else s).to(device))

    hessians = {}
    if one_pass:
        def make_cpu_hook(n):
            def hook(module, args):
                x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
                gram = (2.0 * (x.T @ x)).cpu()
                if n in hessians:
                    hessians[n].add_(gram)
                else:
                    hessians[n] = gram
            return hook

        handles = [mod.register_forward_pre_hook(make_cpu_hook(n))
                   for n, mod in targets.items()]
        try:
            for ids in seqs:
                model(ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return hessians

    for key in sorted(groups, key=sort_key):
        acc = {}

        def make_hook(n):
            def hook(module, args):
                x = args[0].detach()
                x = x.reshape(-1, x.shape[-1]).float()
                gram = 2.0 * (x.T @ x)
                if n in acc:
                    acc[n].add_(gram)
                else:
                    acc[n] = gram
            return hook

        handles = [targets[n].register_forward_pre_hook(make_hook(n))
                   for n in groups[key]]
        try:
            for ids in seqs:
                model(ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        for n, h in acc.items():
            hessians[n] = h.cpu()
        del acc
    return hessians


@torch.no_grad()
def int8_row_fakequant(w):
    """Per-row symmetric int8 fake-quant (for tied embed_tokens / lm_head).
    Stored bits: 8b/weight + fp16 scale per row."""
    wf = w.float()
    scale = wf.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = (wf / scale).round().clamp(-127, 127)
    deq = (q * scale).to(w.dtype)
    stored_bits = w.numel() * 8 + w.shape[0] * 16
    return deq, stored_bits


@torch.no_grad()
def gptq_quantize_linear(linear, H, group=GROUP, damping=DAMPING,
                         act_order: bool = False):
    """GPTQ-quantize linear.weight to int4 group-`group` in place.

    H: (in, in) Hessian from hessian_capture. Damping lambda * mean(diag(H))
    is added to the diagonal before inversion (escalated x10 if Cholesky
    still fails on a numerically indefinite H). When act_order=True, columns
    are processed in descending diag(H) order using static natural-group
    scale/zero (0 extra stored metadata bits). Returns (dequantized weight,
    stored_bits) with the same byte convention as int4_group_fakequant.

    NOTE: this replaces linear.weight.data in place. On a tied model
    (Qwen2.5-1.5B, tie_word_embeddings=true) calling this on lm_head also
    rewrites embed_tokens — see the loud warning in quantize_model.
    """
    w0 = linear.weight.detach()
    dev, dt = w0.device, w0.dtype
    W = w0.to("cpu", torch.float32)
    out, inf = W.shape
    H = H.to("cpu", torch.float32)

    pad = (-inf) % group
    if pad:  # zero-weight pad columns with a benign diagonal Hessian block
        W = torch.nn.functional.pad(W, (0, pad))
        Hp = H.new_zeros(inf + pad, inf + pad)
        Hp[:inf, :inf] = H
        Hp[inf:, inf:] = torch.eye(pad) * torch.diagonal(H).mean().clamp(min=1e-8)
        H = Hp
    n = W.shape[1]

    dead = torch.diagonal(H) <= 0  # columns that never fired in calibration
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    qmax = 2 ** BITS - 1
    if act_order:
        # Static natural-group quant params before permutation (0 extra g_idx bits)
        wg = W.reshape(out, -1, group)
        wmin = wg.amin(-1)
        wmax = wg.amax(-1)
        g_scale = (wmax - wmin).clamp(min=1e-8) / qmax  # (out, n_groups)
        g_zero = (-wmin / g_scale).round()              # (out, n_groups)
        perm = torch.argsort(torch.diagonal(H), descending=True)
        invperm = torch.argsort(perm)
        W = W[:, perm]
        H = H[perm][:, perm]
        col_group = perm // group

    # Upper Cholesky factor U of H^{-1} (H^{-1} = U^T U) drives both the
    # per-column error scale (diagonal) and the compensation direction.
    U = None
    damp = damping * torch.diagonal(H).mean()
    for _ in range(4):
        try:
            Hd = H.clone()
            Hd.diagonal().add_(damp)
            U = torch.linalg.cholesky(
                torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True)
            break
        except torch.linalg.LinAlgError:
            damp = damp * 10.0
    if U is None:
        raise torch.linalg.LinAlgError(
            f"cholesky failed even at damping x1000 ({damp:.3e})")

    Q = torch.zeros_like(W)
    for i1 in range(0, n, group):  # one OBQ block == one quantization group
        i2 = min(i1 + group, n)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        if not act_order:
            # group params from the current (compensated) block weights
            wmin = W1.amin(-1, keepdim=True)
            wmax = W1.amax(-1, keepdim=True)
            scale = ((wmax - wmin).clamp(min=1e-8) / qmax)[:, 0]
            zero = (-wmin[:, 0] / scale).round()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for j in range(cnt):
            w = W1[:, j]
            d = U1[j, j]
            if act_order:
                gi = int(col_group[i1 + j].item())
                sc = g_scale[:, gi]
                zr = g_zero[:, gi]
            else:
                sc, zr = scale, zero
            q = (w / sc + zr).round().clamp(0, qmax)
            qdeq = (q - zr) * sc
            Q1[:, j] = qdeq
            err = (w - qdeq) / d
            W1[:, j:] -= err.unsqueeze(1) * U1[j, j:].unsqueeze(0)
            Err1[:, j] = err
        Q[:, i1:i2] = Q1
        if i2 < n:  # push this block's total error into all later columns
            W[:, i2:] -= Err1.matmul(U[i1:i2, i2:])

    if act_order:
        Q = Q[:, invperm]
    deq = Q[:, :inf]
    stored_bits = int4_group_stored_bits(out, inf, group)
    linear.weight.data = deq.to(device=dev, dtype=dt)
    return linear.weight.data, stored_bits


@torch.no_grad()
def quantize_model(model, hessians, group=GROUP, damping=DAMPING,
                   act_order: bool = False, embed_bits: int = 4):
    """GPTQ-quantize all target Linears in place; return (orig_bits, q_bits)
    with script 23's conventions (orig = numel * 16 vs bf16 baseline).
    Pops each Hessian as it is consumed (frees the 321 MB down_proj Hs).
    embed_bits: 4 (legacy script-23/28 GPTQ int4 on lm_head), 8 (per-row
    symmetric int8 on tied lm_head/embed_tokens), or 16 (keep bf16)."""
    orig_bits = 0
    q_bits = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and _is_quant_target(name):
            w = mod.weight.data
            orig_bits += w.numel() * 16  # vs bf16 baseline
            H = hessians.pop(name, None)
            if name.endswith("lm_head") and embed_bits != 4:
                if embed_bits == 8:
                    deq, sb = int8_row_fakequant(w)
                    mod.weight.data = deq
                    q_bits += sb
                elif embed_bits == 16:
                    q_bits += w.numel() * 16
                else:
                    raise ValueError(f"Unsupported embed_bits={embed_bits}")
                continue
            assert H is not None, f"Missing Hessian for {name}"
            _, sb = gptq_quantize_linear(
                mod, H, group=group, damping=damping, act_order=act_order)
            q_bits += sb
    return orig_bits, q_bits
