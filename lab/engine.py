"""Our own forward pass for Qwen3.5, with our own cache.

We reuse the *weights* (and a couple of small helpers) from the HF modules, but the control flow is ours.
This is what later steps will keep modifying: dtype, attention kernel, quantized matmuls, batching, ...

Qwen3.5-2B layer layout: [linear, linear, linear, full] x 6
  - "full_attention" layers (6):  softmax attention -> need a KV cache that GROWS with every token.
  - "linear_attention" layers (18): Gated DeltaNet -> need a FIXED-SIZE state per layer:
        conv_state:      last (kernel-1) inputs of the short causal conv1d
        recurrent_state: the [heads, d_k, d_v] "memory" matrix updated by the delta rule
So unlike a pure transformer, 3/4 of the layers have O(1) memory and O(1) work per new token.
"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    apply_rotary_pos_emb,
    l2norm,
    torch_chunk_gated_delta_rule,
)


# --------------------------------------------------------------------------------------------- cache
@dataclass
class LayerCache:
    # full attention: [B, kv_heads, T, head_dim]
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    # gated deltanet
    conv_state: torch.Tensor | None = None  # [B, conv_dim, kernel-1]
    recurrent_state: torch.Tensor | None = None  # [B, v_heads, d_k, d_v], fp32


@dataclass
class Cache:
    layers: list[LayerCache]
    seen: int = 0  # tokens already processed (= position offset of the next token)

    @classmethod
    def empty(cls, n_layers: int) -> "Cache":
        return cls([LayerCache() for _ in range(n_layers)])

    def nbytes(self) -> dict:
        """How much memory each kind of state uses. KV grows with length, DeltaNet state doesn't."""
        out = {"kv": 0, "conv": 0, "recurrent": 0}
        for lc in self.layers:
            for name, t in (("kv", lc.k), ("kv", lc.v), ("conv", lc.conv_state),
                            ("recurrent", lc.recurrent_state)):
                if t is not None:
                    out[name] += t.numel() * t.element_size()
        return out


# --------------------------------------------------------------------------------------------- layers
def attention(attn, x, cos, sin, lc: LayerCache | None, offset: int):
    """Gated softmax attention (GQA). Mirrors Qwen3_5Attention.forward, plus our KV cache."""
    B, T, _ = x.shape
    D = attn.head_dim

    q, gate = torch.chunk(attn.q_proj(x).view(B, T, -1, D * 2), 2, dim=-1)
    gate = gate.reshape(B, T, -1)
    q = attn.q_norm(q).transpose(1, 2)                                     # [B, H, T, D]
    k = attn.k_norm(attn.k_proj(x).view(B, T, -1, D)).transpose(1, 2)      # [B, KVH, T, D]
    v = attn.v_proj(x).view(B, T, -1, D).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    if lc is not None:
        # THE KV CACHE: keep every past key/value so we never recompute them.
        # (torch.cat reallocates every step; a preallocated buffer is a later optimization.)
        if lc.k is not None:
            k = torch.cat([lc.k, k], dim=2)
            v = torch.cat([lc.v, v], dim=2)
        lc.k, lc.v = k, v

    # GQA: 8 query heads share 2 kv heads
    rep = attn.num_key_value_groups
    k = k.repeat_interleave(rep, dim=1)
    v = v.repeat_interleave(rep, dim=1)

    scores = (q @ k.transpose(-1, -2)) * attn.scaling                     # [B, H, T, Tk]
    if T > 1:
        # causal mask in absolute positions: query at offset+i may see keys 0..offset+i
        Tk = k.shape[2]
        qpos = torch.arange(T, device=x.device)[:, None] + offset
        kpos = torch.arange(Tk, device=x.device)[None, :]
        scores = scores.masked_fill(kpos > qpos, float("-inf"))
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = (probs @ v).transpose(1, 2).reshape(B, T, -1)
    out = out * torch.sigmoid(gate)
    return attn.o_proj(out)


def delta_rule_step(q, k, v, g, beta, state):
    """One decode step of the gated delta rule, written out explicitly.

    q,k: [B, 1, Hk, dk]   v: [B, 1, Hv, dv]   g,beta: [B, 1, Hv]   state: [B, Hv, dk, dv] (fp32)
    """
    Hk, Hv = k.shape[2], v.shape[2]
    if Hk != Hv:
        q = q.repeat_interleave(Hv // Hk, dim=2)
        k = k.repeat_interleave(Hv // Hk, dim=2)
    q, k, v = (t[:, 0].float() for t in (q, k, v))                         # [B, Hv, d]
    q = l2norm(q) / (q.shape[-1] ** 0.5)
    k = l2norm(k)
    g, beta = g[:, 0].float(), beta[:, 0].float()                          # [B, Hv]

    state = state * g.exp()[..., None, None]                               # forget (decay)
    pred = (state * k[..., None]).sum(-2)                                  # what memory recalls for k
    delta = (v - pred) * beta[..., None]                                   # error-correcting write
    state = state + k[..., None] * delta[..., None, :]                     # S += k (x) delta
    out = (state * q[..., None]).sum(-2)                                   # read with q
    return out[:, None], state                                             # [B, 1, Hv, dv]


def deltanet(dn, x, lc: LayerCache | None):
    """Gated DeltaNet. Mirrors Qwen3_5GatedDeltaNet.forward, plus our conv/recurrent cache."""
    B, T, _ = x.shape
    K = dn.conv_kernel_size

    mixed = dn.in_proj_qkv(x).transpose(1, 2)                              # [B, C, T]
    z = dn.in_proj_z(x).reshape(B, T, -1, dn.head_v_dim)
    b = dn.in_proj_b(x)
    a = dn.in_proj_a(x)

    # short causal depthwise conv over time: needs the previous K-1 inputs
    prev = lc.conv_state if (lc is not None and lc.conv_state is not None) else None
    if prev is None:
        prev = mixed.new_zeros(B, mixed.shape[1], K - 1)
    xin = torch.cat([prev, mixed], dim=-1)                                 # [B, C, K-1+T]
    if lc is not None:
        lc.conv_state = xin[:, :, -(K - 1):]
    mixed = F.silu(F.conv1d(xin, dn.conv1d.weight, dn.conv1d.bias, groups=xin.shape[1]))
    mixed = mixed.transpose(1, 2)                                          # [B, T, C]

    q, k, v = torch.split(mixed, [dn.key_dim, dn.key_dim, dn.value_dim], dim=-1)
    q = q.reshape(B, T, -1, dn.head_k_dim)
    k = k.reshape(B, T, -1, dn.head_k_dim)
    v = v.reshape(B, T, -1, dn.head_v_dim)
    beta = b.sigmoid()
    g = -dn.A_log.float().exp() * F.softplus(a.float() + dn.dt_bias)

    state = lc.recurrent_state if lc is not None else None
    if T == 1 and state is not None:
        out, state = delta_rule_step(q, k, v, g, beta, state)
        out = out.to(x.dtype)
    else:
        # prefill: many tokens at once. HF's chunked form computes the same recurrence in parallel
        # blocks of 64 tokens; writing our own version of this is a later optimization step.
        out, state = torch_chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=state,
            output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
    if lc is not None:
        lc.recurrent_state = state

    out = dn.norm(out.reshape(-1, dn.head_v_dim), z.reshape(-1, dn.head_v_dim))
    return dn.out_proj(out.reshape(B, T, -1))


# --------------------------------------------------------------------------------------------- model
def forward(model, input_ids: torch.Tensor, cache: Cache | None = None, last_only: bool = True):
    """Run the model on input_ids (new tokens only, if a cache is given).

    last_only=True computes logits just for the final position. With a 248k vocab, the lm_head
    over a 128-token prompt is a 128x2048x248320 matmul we'd otherwise throw away.
    """
    m = model.model
    B, T = input_ids.shape
    offset = cache.seen if cache is not None else 0

    h = m.embed_tokens(input_ids)
    pos = (torch.arange(T, device=h.device) + offset).view(1, 1, T).expand(3, B, T)
    cos, sin = m.rotary_emb(h, pos)

    for i, layer in enumerate(m.layers):
        lc = cache.layers[i] if cache is not None else None
        r = h
        h = layer.input_layernorm(h)
        if layer.block_type == "linear_attention":
            h = deltanet(layer.linear_attn, h, lc)
        else:
            h = attention(layer.self_attn, h, cos, sin, lc, offset)
        h = r + h
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    h = m.norm(h)
    if last_only:
        h = h[:, -1:]
    if cache is not None:
        cache.seen += T
    return model.lm_head(h)
