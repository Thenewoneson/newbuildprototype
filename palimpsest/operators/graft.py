"""Function-preserving graft (blueprint §3.6, §9.1).

Each source attention sublayer is wrapped in a gated superposition
    y = (1 - g) * y_teacher + g * y_palimpsest,  g = 0 at init,
so the grafted model starts exactly at the teacher function while the new
memory path (fitted delta + local window, through the inherited o_proj)
runs alongside. Gates are opened per layer later; g=0 must be bitwise
teacher-equal, which also enforces that the new path stays finite.
"""

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from palimpsest.operators.decode import LayerState
from palimpsest.operators.fitting import (
    GatedDeltaFitter, eval_delta_layer, local_softmax_outputs,
)

LOCAL_WINDOW = 64
SINK = 4


class GraftedAttention(torch.nn.Module):
    """Per-head gated superposition. `gate` is a per-Q-head vector; head h
    at gate g_h has its pre-o_proj output mixed as (1-g_h)*teacher + g_h*new.
    Teacher heads keep the teacher module's exact numerics (substitution
    happens via an ephemeral o_proj pre-hook)."""

    def __init__(self, teacher_attn, fitter: GatedDeltaFitter,
                 window: int = LOCAL_WINDOW, sink: int = SINK):
        super().__init__()
        self.teacher = teacher_attn
        self.fitter = fitter
        self.window, self.sink = window, sink
        cfg = teacher_attn.config
        self.n_q = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.d_h = cfg.hidden_size // cfg.num_attention_heads
        self.register_buffer("gate", torch.zeros(self.n_q))

    def palimpsest_heads(self, hidden_states, position_embeddings):
        """Per-head new-path outputs, pre-o_proj: (B, n_q, T, d_h)."""
        B, T, _ = hidden_states.shape
        assert B == 1, "v0 graft path is batch-1"
        shape = (B, T, -1, self.d_h)
        q_raw = self.teacher.q_proj(hidden_states).view(shape).transpose(1, 2)
        k_raw = self.teacher.k_proj(hidden_states).view(shape).transpose(1, 2)
        v = self.teacher.v_proj(hidden_states).view(shape).transpose(1, 2)
        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)

        local = local_softmax_outputs(
            q_rot[0], k_rot[0], v[0], self.window, self.n_q // self.n_kv,
            sink=self.sink,
        )[None]
        batch = {"q_raw": q_raw, "k_raw": k_raw, "v": v}
        mask = torch.ones(B, T, device=hidden_states.device)
        delta = eval_delta_layer(self.fitter, batch, mask)
        return (delta + local).to(hidden_states.dtype)

    def palimpsest_path(self, hidden_states, position_embeddings):
        o_heads = self.palimpsest_heads(hidden_states, position_embeddings)
        B, _, T, _ = o_heads.shape
        merged = o_heads.transpose(1, 2).reshape(B, T, -1)
        return self.teacher.o_proj(merged)

    def enable_stateful(self, store_enabled=True, n_store=128):
        self.state = LayerState(self.fitter, self.n_q, self.n_kv, self.d_h,
                                next(self.teacher.parameters()).device,
                                store_enabled=store_enabled, n_store=n_store)

    def disable_stateful(self):
        self.state = None

    def project_token(self, hidden_states, position_embeddings):
        """Single-token projections. hidden_states: (1,1,hidden).
        Returns q_raw,q_rot (n_q,d), k_raw,k_rot,v (n_kv,d)."""
        shape = (1, 1, -1, self.d_h)
        q_raw = self.teacher.q_proj(hidden_states).view(shape).transpose(1, 2)
        k_raw = self.teacher.k_proj(hidden_states).view(shape).transpose(1, 2)
        v = self.teacher.v_proj(hidden_states).view(shape).transpose(1, 2)
        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)
        return (q_raw[0, :, 0], q_rot[0, :, 0], k_raw[0, :, 0],
                k_rot[0, :, 0], v[0, :, 0])


    def batched_stateful_path(self, hidden_states, position_embeddings):
        """Whole-prompt X0 prefill (opt-in via _batch_replay): the layer's
        own q/k/v drive an exact LayerState replay (store-aware, finalizing
        the state), and per-token outputs equal the serial step() outputs.
        Returns post-o_proj (B, T, hidden)."""
        from palimpsest.operators.decode import batched_subset_read
        B, T, _ = hidden_states.shape
        assert B == 1, "batched stateful prefill is batch-1"
        shape = (B, T, -1, self.d_h)
        q_raw = self.teacher.q_proj(hidden_states).view(shape).transpose(1, 2)
        k_raw = self.teacher.k_proj(hidden_states).view(shape).transpose(1, 2)
        v = self.teacher.v_proj(hidden_states).view(shape).transpose(1, 2)
        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)
        store_idx, delta_out = self.state.replay_batch(
            q_raw[0], k_raw[0], q_rot[0], k_rot[0], v[0])
        subset = batched_subset_read(
            q_rot[0], k_rot[0], v[0], store_idx, self.state.sharp, q_raw[0],
            self.n_q // self.n_kv)
        merged = (subset + delta_out).transpose(0, 1).reshape(B, T, -1)
        return self.teacher.o_proj(merged.to(hidden_states.dtype))

    def forward(self, hidden_states, position_embeddings, attention_mask,
                past_key_values=None, **kwargs):
        # Batched X0 prefill (batch_prefill_x0 sets _batch_replay for one
        # forward): whole-prompt store-aware composite through the live state.
        if (getattr(self, "_batch_replay", False)
                and getattr(self, "state", None) is not None
                and hidden_states.shape[1] > 1
                and past_key_values is None
                and bool((self.gate == 1).all())):
            return self.batched_stateful_path(hidden_states, position_embeddings), None

        # Stateful decode: single-token step with live bounded state.
        if getattr(self, "state", None) is not None and hidden_states.shape[1] == 1:
            q_raw, q_rot, k_raw, k_rot, v = self.project_token(
                hidden_states, position_embeddings)
            o_new = self.state.step(q_raw, k_raw, q_rot, k_rot, v)
            if bool((self.gate == 1).all()):
                # Fully converted layer: teacher never runs. In mixed configs
                # we still append k/v so the shared Cache bookkeeping (which
                # transformers reads for masks/positions) stays consistent —
                # a bookkeeping tax, dead weight for this layer. In pure X0
                # mode past_key_values is None and nothing grows.
                if past_key_values is not None:
                    past_key_values.update(
                        k_rot[None, :, None, :], v[None, :, None, :],
                        self.teacher.layer_idx,
                    )
                merged = o_new.reshape(1, 1, -1).to(hidden_states.dtype)
                return self.teacher.o_proj(merged), None
            gates = self.gate.to(hidden_states.dtype)

            def substitute(module, args):
                x = args[0]
                xh = x.view(1, 1, self.n_q, self.d_h).clone()
                g = gates[None, None, :, None]
                xh = (1 - g) * xh + g * o_new[None, None].to(x.dtype)
                return (xh.reshape(1, 1, -1),)

            handle = self.teacher.o_proj.register_forward_pre_hook(substitute)
            try:
                return self.teacher(
                    hidden_states, position_embeddings, attention_mask,
                    past_key_values=past_key_values, **kwargs,
                )
            finally:
                handle.remove()

        # Gate fast paths are mathematically exact: all-zero equals the
        # teacher, all-one equals the new path. Skipping the unused branch
        # avoids a full delta scan (or eager attention) per forward. The
        # mixed path substitutes per-head slices via an o_proj pre-hook so
        # ungated heads keep the teacher module's exact numerics.
        if bool((self.gate == 0).all()):
            return self.teacher(
                hidden_states, position_embeddings, attention_mask,
                past_key_values=past_key_values, **kwargs,
            )
        if bool((self.gate == 1).all()) and past_key_values is None:
            return self.palimpsest_path(hidden_states, position_embeddings), None

        o_new = self.palimpsest_heads(hidden_states, position_embeddings)
        gates = self.gate.to(o_new.dtype)

        def substitute(module, args):
            x = args[0]
            B, T, _ = x.shape
            xh = x.view(B, T, self.n_q, self.d_h).clone()
            mix = o_new.transpose(1, 2)  # (B, T, n_q, d_h)
            g = gates[None, None, :, None]
            xh = (1 - g) * xh + g * mix
            return (xh.reshape(B, T, -1),)

        handle = self.teacher.o_proj.register_forward_pre_hook(substitute)
        try:
            return self.teacher(
                hidden_states, position_embeddings, attention_mask,
                past_key_values=past_key_values, **kwargs,
            )
        finally:
            handle.remove()


def graft_model(model, fits_dir=None, device=None, fits_tag="delta_local",
                window=LOCAL_WINDOW, sink=SINK):
    """Wrap every layer's attention. Loads fitted delta weights when
    available; otherwise uses init weights (g=0 keeps the model exact
    either way — only gate-opening quality differs)."""
    cfg = model.config
    n_q, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    d_h = cfg.hidden_size // n_q
    loaded = 0
    for i, layer in enumerate(model.model.layers):
        fitter = GatedDeltaFitter(n_q, n_kv, d_h, device or model.device)
        if fits_dir is not None:
            path = fits_dir / f"L{i:02d}_{fits_tag}.pt"
            if path.exists():
                fitter.load_state_dict(
                    torch.load(path, weights_only=True, map_location="cpu")
                )
                loaded += 1
        layer.self_attn = GraftedAttention(
            layer.self_attn, fitter, window=window, sink=sink
        ).to(model.device)
    return model, loaded
