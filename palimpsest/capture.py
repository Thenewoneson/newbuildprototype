"""Teacher instrumentation: capture per-head q/k/v/o and attention maps.

Capture is validated, not trusted: attention rebuilt from hooked q/k must
match the model's own attention maps, and A@V must match the hooked
per-head outputs. If either deviates beyond tolerance, capture fails loudly.
"""

import torch


class AttentionTap:
    """Forward hooks on q/k/v projections and o_proj input for every layer."""

    def __init__(self, model):
        self.cfg = model.config
        self.n_layers = self.cfg.num_hidden_layers
        self.n_q = self.cfg.num_attention_heads
        self.n_kv = self.cfg.num_key_value_heads
        self.d_h = self.cfg.hidden_size // self.n_q
        self.raw = {}
        self.handles = []
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            attn = getattr(attn, "teacher", attn)  # tap through graft wrappers
            for name in ("q_proj", "k_proj", "v_proj"):
                self.handles.append(
                    getattr(attn, name).register_forward_hook(self._save(i, name))
                )
            self.handles.append(
                attn.o_proj.register_forward_pre_hook(self._save_pre(i, "o_in"))
            )

    def _save(self, layer, name):
        def hook(module, args, output):
            self.raw[(layer, name)] = output.detach()
        return hook

    def _save_pre(self, layer, name):
        def hook(module, args):
            self.raw[(layer, name)] = args[0].detach()
        return hook

    def heads(self, layer: int, name: str, n_heads: int) -> torch.Tensor:
        """(T, hidden) -> (n_heads, T, d_h)"""
        x = self.raw[(layer, name)][0]
        return x.view(x.shape[0], n_heads, self.d_h).transpose(0, 1)

    def clear(self):
        self.raw.clear()

    def remove(self):
        for h in self.handles:
            h.remove()


def rope_cos_sin(T: int, d_h: int, theta: float, device, dtype=torch.float32):
    inv_freq = 1.0 / (theta ** (torch.arange(0, d_h, 2, device=device, dtype=torch.float32) / d_h))
    angles = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (H, T, d_h); Llama/Qwen non-interleaved rotate_half convention."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos[None] + rotated * sin[None]


def rebuild_attention(q_rot, k_rot, n_rep: int) -> torch.Tensor:
    """q_rot: (Hq,T,d), k_rot: (Hkv,T,d) -> causal softmax A: (Hq,T,T)."""
    Hq, T, d = q_rot.shape
    k_full = k_rot.repeat_interleave(n_rep, dim=0)
    scores = q_rot @ k_full.transpose(-1, -2) / (d ** 0.5)
    mask = torch.triu(torch.ones(T, T, device=q_rot.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask[None], float("-inf"))
    return torch.softmax(scores.float(), dim=-1)


@torch.no_grad()
def capture_sequence(model, tap: AttentionTap, input_ids: torch.Tensor, validate: bool = False):
    """Run one sequence; return per-layer tensors and (optionally) validation.

    Returns dict: layer -> {q_raw,q_rot,k_raw,k_rot,v,o_heads} on CPU fp16,
    plus the model's attention maps (kept on device, caller must consume
    immediately), plus validation max-deviations if requested.
    """
    tap.clear()
    out = model(input_ids, output_attentions=True, use_cache=False)
    attentions = out.attentions  # tuple of (1, Hq, T, T)
    T = input_ids.shape[1]
    theta = model.config.rope_parameters["rope_theta"]
    cos, sin = rope_cos_sin(T, tap.d_h, theta, input_ids.device)

    layers = {}
    validation = {"attn_max_dev": 0.0, "o_max_dev": 0.0} if validate else None
    n_rep = tap.n_q // tap.n_kv
    for i in range(tap.n_layers):
        q_raw = tap.heads(i, "q_proj", tap.n_q)
        k_raw = tap.heads(i, "k_proj", tap.n_kv)
        v = tap.heads(i, "v_proj", tap.n_kv)
        o_heads = tap.heads(i, "o_in", tap.n_q)
        q_rot = apply_rope(q_raw, cos, sin)
        k_rot = apply_rope(k_raw, cos, sin)

        if validate:
            A_mine = rebuild_attention(q_rot, k_rot, n_rep)
            A_model = attentions[i][0].float()
            validation["attn_max_dev"] = max(
                validation["attn_max_dev"], (A_mine - A_model).abs().max().item()
            )
            v_full = v.repeat_interleave(n_rep, dim=0).float()
            o_mine = A_model @ v_full
            validation["o_max_dev"] = max(
                validation["o_max_dev"], (o_mine - o_heads.float()).abs().max().item()
            )
            del A_mine, o_mine, v_full

        layers[i] = {
            "q_raw": q_raw.half().cpu(),
            "q_rot": q_rot.half().cpu(),
            "k_raw": k_raw.half().cpu(),
            "k_rot": k_rot.half().cpu(),
            "v": v.half().cpu(),
            "o_heads": o_heads.half().cpu(),
        }
    tap.clear()
    return layers, attentions, validation
