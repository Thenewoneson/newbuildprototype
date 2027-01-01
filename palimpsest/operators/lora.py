"""Mergeable low-rank backbone adaptation for Stage-H X0 recovery (Blueprint §19.5).

Attaches zero-initialized LoRA adapters (B @ A * alpha / r) to Qwen2 decoder
linear projections during end-to-end distillation. Supports:
  - exact zero-perturbation initialization (step 0 matches pre-LoRA checkpoint),
  - context manager `lora_disabled(model)` for pristine teacher forwards without
    a second model copy,
  - exact in-place weight merge `merge_lora(model)` yielding a standard
    Qwen2ForCausalLM with 0 extra parameters, 0 extra disk bytes, and 0 extra
    inference latency.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """Drop-in wrapper around nn.Linear adding zero-init low-rank delta."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}")
        self.base = base
        self.r = r
        self.alpha = float(alpha)
        self.scale = self.alpha / self.r
        dev = base.weight.device
        dt = base.weight.dtype
        self.A = nn.Parameter(
            torch.randn(r, base.in_features, device=dev, dtype=dt)
            * (1.0 / math.sqrt(base.in_features))
        )
        self.B = nn.Parameter(
            torch.zeros(base.out_features, r, device=dev, dtype=dt)
        )
        self.enabled = True

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.enabled:
            y = y + F.linear(F.linear(x, self.A), self.B) * self.scale
        return y

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Fold LoRA delta into base Linear in place and return base."""
        delta = (self.B @ self.A) * self.scale
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        return self.base


def _iter_target_parents(model, targets=DEFAULT_TARGETS):
    target_set = set(targets)
    for li, layer in enumerate(model.model.layers):
        attn = getattr(layer.self_attn, "teacher", layer.self_attn)
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if attr in target_set and hasattr(attn, attr):
                yield f"L{li:02d}.{attr}", attn, attr
        for attr in ("gate_proj", "up_proj", "down_proj"):
            if attr in target_set and hasattr(layer.mlp, attr):
                yield f"L{li:02d}.{attr}", layer.mlp, attr


def attach_lora(model, r: int = 16, alpha: float = 32.0,
                targets=DEFAULT_TARGETS, unfreeze_norms: bool = True) -> list[nn.Parameter]:
    """Wrap target linears with LoRALinear and return all trainable params."""
    params: list[nn.Parameter] = []
    for _, parent, attr in _iter_target_parents(model, targets):
        mod = getattr(parent, attr)
        if not isinstance(mod, LoRALinear):
            mod = LoRALinear(mod, r=r, alpha=alpha)
            setattr(parent, attr, mod)
        mod.A.requires_grad_(True)
        mod.B.requires_grad_(True)
        params.extend([mod.A, mod.B])

    if unfreeze_norms:
        for layer in model.model.layers:
            for nm in (layer.input_layernorm, layer.post_attention_layernorm):
                nm.weight.requires_grad_(True)
                params.append(nm.weight)
        model.model.norm.weight.requires_grad_(True)
        params.append(model.model.norm.weight)
    return params


@contextmanager
def lora_disabled(model):
    """Temporarily disable all LoRA adapters (for pristine teacher forwards)."""
    wrapped = [m for m in model.modules() if isinstance(m, LoRALinear)]
    prev = [m.enabled for m in wrapped]
    for m in wrapped:
        m.enabled = False
    try:
        yield
    finally:
        for m, p in zip(wrapped, prev):
            m.enabled = p


@torch.no_grad()
def merge_lora(model, targets=DEFAULT_TARGETS) -> int:
    """Merge all LoRALinear deltas into base nn.Linear weights and unwrap."""
    merged = 0
    for _, parent, attr in _iter_target_parents(model, targets):
        mod = getattr(parent, attr)
        if isinstance(mod, LoRALinear):
            setattr(parent, attr, mod.merged_linear())
            merged += 1
    return merged


def save_backbone_patch(model, path: Path, r: int, alpha: float,
                        targets=DEFAULT_TARGETS) -> None:
    """Save compact LoRA deltas + norm weights (only ~75 MB vs 6 GB full model)."""
    payload = {"r": r, "alpha": alpha, "targets": list(targets), "lora": {}, "norms": {}}
    for key, parent, attr in _iter_target_parents(model, targets):
        mod = getattr(parent, attr)
        if isinstance(mod, LoRALinear):
            payload["lora"][key] = {
                "A": mod.A.detach().cpu(),
                "B": mod.B.detach().cpu(),
            }
    for li, layer in enumerate(model.model.layers):
        payload["norms"][f"L{li:02d}.input_layernorm"] = layer.input_layernorm.weight.detach().cpu()
        payload["norms"][f"L{li:02d}.post_attention_layernorm"] = layer.post_attention_layernorm.weight.detach().cpu()
    payload["norms"]["model.norm"] = model.model.norm.weight.detach().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


@torch.no_grad()
def apply_backbone_patch(model, path: Path, merge: bool = True) -> dict:
    """Load a saved Stage-H backbone patch onto a fresh Qwen2ForCausalLM.
    If merge=True, folds LoRA directly into linear weights (zero runtime overhead);
    if merge=False, attaches LoRALinear wrappers with loaded A/B for training resume."""
    payload = torch.load(path, weights_only=True, map_location="cpu")
    r = int(payload["r"])
    alpha = float(payload["alpha"])
    targets = tuple(payload["targets"])
    scale = alpha / r

    if merge:
        for key, parent, attr in _iter_target_parents(model, targets):
            if key in payload["lora"]:
                lin = getattr(parent, attr)
                if isinstance(lin, LoRALinear):
                    lin = lin.base
                A = payload["lora"][key]["A"].to(lin.weight.device, lin.weight.dtype)
                B = payload["lora"][key]["B"].to(lin.weight.device, lin.weight.dtype)
                lin.weight.data.add_((B @ A) * scale)
    else:
        attach_lora(model, r=r, alpha=alpha, targets=targets, unfreeze_norms=True)
        for key, parent, attr in _iter_target_parents(model, targets):
            if key in payload["lora"]:
                mod = getattr(parent, attr)
                mod.A.data.copy_(payload["lora"][key]["A"].to(mod.A.device, mod.A.dtype))
                mod.B.data.copy_(payload["lora"][key]["B"].to(mod.B.device, mod.B.dtype))

    norms = payload.get("norms", {})
    for li, layer in enumerate(model.model.layers):
        k1 = f"L{li:02d}.input_layernorm"
        k2 = f"L{li:02d}.post_attention_layernorm"
        if k1 in norms:
            layer.input_layernorm.weight.data.copy_(norms[k1].to(layer.input_layernorm.weight.device, layer.input_layernorm.weight.dtype))
        if k2 in norms:
            layer.post_attention_layernorm.weight.data.copy_(norms[k2].to(layer.post_attention_layernorm.weight.device, layer.post_attention_layernorm.weight.dtype))
    if "model.norm" in norms:
        w = model.model.norm.weight
        w.data.copy_(norms["model.norm"].to(w.device, w.dtype))
    return payload
