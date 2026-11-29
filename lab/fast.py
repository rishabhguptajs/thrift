"""Step 3: a faster DECODE path. Same math as lab/engine.py, fewer GPU kernels.

Why this file exists (see tools/profile_decode.py for the numbers):
  - A bf16 decode step on the M4 is GPU-bound, not Python-bound: the CPU enqueues a whole token in ~7 ms
    while the GPU needs ~52 ms. So removing host syncs / .item() buys nothing.
  - Of those ~52 ms, ~38 ms is the 187 matmuls streaming 3.76 GB of weights at ~99 GB/s. That part is
    the floor for PyTorch's MPS matmul kernels (a 2048x248k lm_head alone is ~10 ms).
  - The other ~14 ms is ~2,300 *tiny* kernels (casts, muls, adds, reductions on vectors of 2048 numbers).
    Each Metal kernel costs ~5 us of GPU time even when it does almost nothing. 2,300 x 5 us ~= 12 ms.
    Plus the DeltaNet decode step was written as broadcast-multiply-then-sum over the 1 MB fp32 state,
    which makes several full passes (and temporaries) over that state per layer.

So step 3 is about KERNEL COUNT and MEMORY PASSES, not about FLOPs:
  1. delta rule step as batched matmuls + in-place updates on the persistent state
  2. precomputed fp32 norm weights + the fused F.rms_norm kernel (1 kernel instead of ~8)
  3. fused projections: one matmul instead of 3-4 per block (weights shared as views: no extra memory)
  4. preallocated KV cache + F.scaled_dot_product_attention (no torch.cat, no repeat_interleave)
  5. RoPE cos/sin table computed once instead of every token
  -- everything above is plain eager PyTorch ("fast_eager" variant) --
  6. a hand-written Metal kernel for the delta-rule update: reads + writes the state ONCE (metal_kernels.py)
  7. torch.compile (inductor's Metal backend) on the fixed-shape pieces of each layer, which fuses the
     remaining chains of small elementwise ops into a few generated kernels

Measured with `tools/profile_decode.py --compare` (bf16, ms per token, same process, interleaved):
    cached 52.0 | fast_eager 44.5 | +Metal 41.8 | +compile 43.3 | +both ("fast") 40.3 | matmuls alone 37.2

Prefill (time-to-first-token) still goes through lab/engine.forward, then its cache is copied into
the preallocated FastCache. Only decode uses the new code.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from lab import engine, metal_kernels


# --------------------------------------------------------------------------------------------- weights
def _fuse_linears(linears: list[torch.nn.Linear], device) -> torch.Tensor:
    """Concatenate the weights of several Linears that read the same input into ONE matrix, and make
    each original Linear's weight a row-slice *view* of it.

    One [sum(out), in] matmul instead of N separate ones: same bytes read, fewer kernel launches
    (two of DeltaNet's projections are 2048->16, which are pure launch overhead at ~6 GB/s).
    Because the originals become views, memory doesn't grow and the step-1/2 "cached" path
    keeps computing exactly the same thing from the same storage.
    """
    for lin in linears:
        assert lin.bias is None, "fusion below assumes bias-free projections (true for Qwen3.5)"
    fused = torch.cat([lin.weight.data for lin in linears], dim=0).to(device)
    row = 0
    for lin in linears:
        n = lin.weight.shape[0]
        lin.weight.data = fused[row:row + n]                               # view, contiguous rows
        row += n
    return fused


def _norm_w(norm) -> torch.Tensor:
    """Qwen3_5RMSNorm computes  norm(x.float()) * (1 + w.float()).  Do the (1 + w).float() ONCE."""
    return (1.0 + norm.weight.float()).contiguous()


@dataclass
class DNWeights:          # one Gated DeltaNet layer
    w_in: torch.Tensor    # [qkv | z | b | a] fused input projection
    splits: tuple         # output sizes of the four parts
    conv_w: torch.Tensor  # [C, 1, K] depthwise conv
    neg_A: torch.Tensor   # -exp(A_log), fp32   (constant per layer: why recompute it every token?)
    dt_bias: torch.Tensor  # fp32
    norm_w: torch.Tensor  # gated RMSNorm weight (plain w, not 1+w), model dtype
    out: torch.Tensor     # out_proj weight


@dataclass
class AttnWeights:        # one gated full-attention layer
    w_qkv: torch.Tensor   # [q+gate | k | v] fused
    splits: tuple
    q_norm: torch.Tensor  # (1 + w).float()
    k_norm: torch.Tensor
    o: torch.Tensor


@dataclass
class LayerWeights:
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    w_gate_up: torch.Tensor  # [gate | up] fused MLP input projection
    w_down: torch.Tensor
    mixer: DNWeights | AttnWeights


@torch.no_grad()
def prepare(model):
    """Build (once) the fused / precomputed weights the fast path needs. Idempotent.

    Memory gotcha (measured): fusing directly on the GPU left "allocated" memory unchanged but grew the
    Metal driver's footprint from 4.3 to 6.4 GB. The freed per-projection weights sit in MPS heaps that
    are shared with weights that are still alive, so empty_cache() can't hand them back. Fix: bring the
    model to the CPU, fuse there, then move it back, so the GPU heaps are allocated once, in final form.
    """
    if getattr(model, "_fast_weights", None) is not None:
        return model._fast_weights
    device = next(model.parameters()).device
    if device.type == "mps":
        model.to("cpu")
        torch.mps.empty_cache()

    # pass 1: fuse (each fused matrix goes straight to `device`; the Linears become views of it)
    fused = []
    for layer in model.model.layers:
        if layer.block_type == "linear_attention":
            dn = layer.linear_attn
            mixer = [dn.in_proj_qkv, dn.in_proj_z, dn.in_proj_b, dn.in_proj_a]
        else:
            at = layer.self_attn
            mixer = [at.q_proj, at.k_proj, at.v_proj]
        fused.append((_fuse_linears(mixer, device), tuple(p.weight.shape[0] for p in mixer),
                      _fuse_linears([layer.mlp.gate_proj, layer.mlp.up_proj], device)))
    model.to(device)   # everything else (params already on `device` are left alone, views stay views)

    # pass 2: per-layer weight bundles + precomputed constants
    layers = []
    for layer, (w_mix, splits, w_gu) in zip(model.model.layers, fused):
        if layer.block_type == "linear_attention":
            dn = layer.linear_attn
            assert dn.conv1d.bias is None
            mixer = DNWeights(
                w_in=w_mix, splits=splits,
                conv_w=dn.conv1d.weight,
                neg_A=-dn.A_log.float().exp(),
                dt_bias=dn.dt_bias.float(),
                norm_w=dn.norm.weight,
                out=dn.out_proj.weight,
            )
        else:
            at = layer.self_attn
            mixer = AttnWeights(
                w_qkv=w_mix, splits=splits,
                q_norm=_norm_w(at.q_norm),
                k_norm=_norm_w(at.k_norm),
                o=at.o_proj.weight,
            )
        layers.append(LayerWeights(
            in_norm=_norm_w(layer.input_layernorm),
            post_norm=_norm_w(layer.post_attention_layernorm),
            w_gate_up=w_gu,
            w_down=layer.mlp.down_proj.weight,
            mixer=mixer,
        ))
    model._fast_weights = layers
    model._fast_final_norm = _norm_w(model.model.norm)
    return layers


def rms_norm(x, w, eps):
    """Same as Qwen3_5RMSNorm: normalize in fp32, scale by (1+w) in fp32, cast back.
    F.rms_norm is ONE fused kernel on MPS; HF's version is pow/mean/add/rsqrt/mul/mul/casts (~8)."""
    return F.rms_norm(x.float(), (x.shape[-1],), w, eps).to(x.dtype)


# --------------------------------------------------------------------------------------------- cache
@dataclass
class FastCache:
    """Like engine.Cache, but everything is allocated once, up front.

    KV: [B, kv_heads, max_len, head_dim] buffers. Each decode step writes ONE slot (a 1 KB copy) instead
    of torch.cat-ing the whole history into a fresh tensor (which re-copies all past K/V every token).
    """
    k: list            # per layer: tensor or None
    v: list
    conv: list         # per layer: [B, C, K-1] (model dtype)
    state: list        # per layer: [B, H, dk, dv] fp32, updated IN PLACE
    cos: torch.Tensor  # [1, max_len, rot_dim] RoPE table for every position we'll ever need
    sin: torch.Tensor
    max_len: int
    seen: int = 0

    @classmethod
    def empty(cls, model, max_len: int, device, batch: int = 1) -> "FastCache":
        cfg, m = model.config, model.model
        dt = model.dtype
        k, v = [], []
        for layer in m.layers:
            if layer.block_type == "linear_attention":
                k.append(None); v.append(None)
            else:
                shape = (batch, cfg.num_key_value_heads, max_len, layer.self_attn.head_dim)
                k.append(torch.zeros(shape, device=device, dtype=dt))
                v.append(torch.zeros(shape, device=device, dtype=dt))
        # RoPE: text-only positions are the same on all 3 mrope axes, so precompute positions 0..max_len-1
        pos = torch.arange(max_len, device=device).view(1, 1, -1).expand(3, 1, -1)
        dummy = torch.zeros(1, device=device, dtype=dt)
        cos, sin = m.rotary_emb(dummy, pos)
        n = len(m.layers)
        return cls(k, v, [None] * n, [None] * n, cos, sin, max_len)

    def nbytes(self) -> dict:
        out = {"kv": 0, "conv": 0, "recurrent": 0}
        for name, ts in (("kv", self.k), ("kv", self.v), ("conv", self.conv), ("recurrent", self.state)):
            out[name] += sum(t.numel() * t.element_size() for t in ts if t is not None)
        return out


@torch.inference_mode()
def prefill_engine(model, input_ids, cache: FastCache) -> torch.Tensor:
    """(Steps 3-4) Process the prompt with the step-1/2 engine, then copy its state into the FastCache.
    Kept for A/B comparison with `prefill`. Returns the first generated token id, [B, 1], on the device."""
    prepare(model)
    ref = engine.Cache.empty(len(model.model.layers))
    logits = engine.forward(model, input_ids, ref)
    T = input_ids.shape[1]
    assert T < cache.max_len
    for i, lc in enumerate(ref.layers):
        if lc.k is not None:
            cache.k[i][:, :, :T] = lc.k
            cache.v[i][:, :, :T] = lc.v
        else:
            cache.conv[i] = lc.conv_state.contiguous()
            cache.state[i] = lc.recurrent_state.contiguous()   # we update this one in place later
    cache.seen = T
    return logits[:, -1, :].argmax(dim=-1, keepdim=True)


# --------------------------------------------------------------------------------------------- layers
# Each layer is written as a PURE TENSOR FUNCTION (tensors + a few int/float constants in, tensors out).
# That lets us run the very same code either eagerly or through torch.compile (see `_kernels` below):
# dynamo traces it once per distinct shape and inductor fuses the chains of small elementwise ops
# (casts, norms, gates, residual adds) into a handful of generated Metal kernels. Matmuls stay
# PyTorch's own kernels either way.

def delta_rule_step(q, k, v, g, beta, S):
    """One gated-delta-rule step, with matmuls and IN-PLACE state updates.

    q, k: [B, H, dk] (fp32, already l2-normalized, q already scaled)   v: [B, H, dv]   g, beta: [B, H]
    S:    [B, H, dk, dv] fp32, modified in place.

    Reference (engine.delta_rule_step) builds [B,H,dk,dv]-sized temporaries for state*k and state*q and
    sums them, i.e. ~6 full passes over the 1 MB state plus allocations. Here:
        S *= exp(g)              decay              (1 pass, in place)
        pred  = k^T S            what memory recalls (matmul: 1 read of S)
        delta = (v - pred)*beta  error-correcting write
        S += k delta^T           rank-1 update      (baddbmm, in place: 1 pass)
        out   = q^T S            read with q        (matmul: 1 read of S)
    Same operations in the same order; only the summation order inside the matmuls can differ.
    """
    B, H, dk = k.shape
    dv = v.shape[-1]
    S.mul_(g.exp()[..., None, None])                                       # forget
    S3 = S.view(B * H, dk, dv)
    pred = torch.bmm(k.reshape(B * H, 1, dk), S3)                          # [BH, 1, dv]
    delta = (v.reshape(B * H, 1, dv) - pred) * beta.reshape(B * H, 1, 1)
    S3.baddbmm_(k.reshape(B * H, dk, 1), delta)                            # S += k (x) delta
    out = torch.bmm(q.reshape(B * H, 1, dk), S3)                           # [BH, 1, dv]
    return out.view(B, H, dv)


def mlp_block(h, post_norm, w_gate_up, w_down, eps: float):
    """h + MLP(rmsnorm(h)) with ONE matmul for gate and up (was two)."""
    x = rms_norm(h, post_norm, eps)
    gate, up = F.linear(x, w_gate_up).chunk(2, dim=-1)
    return h + F.linear(F.silu(gate) * up, w_down)




def deltanet_pre(h, conv, in_norm, w_in, conv_w, neg_A, dt_bias,
                 splits: tuple, Hk: int, Hv: int, dk: int, dv: int, eps: float):
    """Gated DeltaNet, everything BEFORE the recurrent-state update, for one token.

    h: [B, 1, hidden]   conv: [B, C, K-1] previous conv inputs.
    Returns q, k [B,Hv,dk] fp32 (normalized, q scaled), v [B,Hv,dv] fp32, g, beta [B,Hv] fp32,
    z [B,1,Hv*dv] (output gate) and the new conv state.
    """
    B = h.shape[0]
    x = rms_norm(h, in_norm, eps)

    # ONE matmul for qkv, z, b, a (was four)
    proj = F.linear(x[:, 0], w_in)                                         # [B, sum(splits)]
    mixed, z, b, a = torch.split(proj, splits, dim=-1)

    # causal depthwise conv over the last K inputs: [prev K-1 | new]  ->  1 output
    xin = torch.cat([conv, mixed[:, :, None]], dim=-1)                     # [B, C, K]
    new_conv = xin[:, :, 1:]
    mixed = F.silu(F.conv1d(xin, conv_w, groups=xin.shape[1]))[:, :, 0]   # [B, C]

    # q and k sit next to each other in `mixed`: cast + l2-normalize both in one go
    mixed = mixed.float()
    qk = mixed[:, :2 * Hk * dk].view(B, 2, Hk, dk)
    qk = qk * torch.rsqrt((qk * qk).sum(-1, keepdim=True) + 1e-6)          # = HF l2norm(), both at once
    q, k = qk[:, 0], qk[:, 1]
    q = q / (dk ** 0.5)                                                    # same op as engine.py (divide)
    v = mixed[:, 2 * Hk * dk:].view(B, Hv, dv)
    if Hk != Hv:                                                           # key heads shared by value heads
        q = q.repeat_interleave(Hv // Hk, dim=1)
        k = k.repeat_interleave(Hv // Hk, dim=1)
    beta = b.sigmoid().float()                                             # sigmoid in model dtype, like ref
    g = neg_A * F.softplus(a.float() + dt_bias)                            # [B, Hv] fp32
    return q, k, v, g, beta, z, new_conv


def deltanet_post(h, out, z, norm_w, w_out, post_norm, w_gate_up, w_down, gn_eps: float, eps: float):
    """Gated DeltaNet AFTER the state update (gated norm, out_proj, residual) + the MLP block."""
    B, Hv, dv = out.shape
    out = out.to(h.dtype)
    # gated RMSNorm, same cast points as Qwen3_5RMSNormGated: norm in fp32 -> model dtype -> *w -> *silu(z) fp32
    out = F.rms_norm(out.float(), (dv,), None, gn_eps).to(h.dtype) * norm_w
    out = (out * F.silu(z.view(B, Hv, dv).float())).to(h.dtype)
    h = h + F.linear(out.reshape(B, 1, -1), w_out)
    return mlp_block(h, post_norm, w_gate_up, w_down, eps)


def attention_pre(h, in_norm, w_qkv, q_norm, k_norm, cos, sin, splits: tuple, D: int, eps: float):
    """Everything in a gated-attention layer BEFORE touching the KV cache. Fixed shapes -> compilable.
    Returns q [B,H,1,D], k/v [B,KVH,1,D], gate [B,1,H*D]."""
    B = h.shape[0]
    x = rms_norm(h, in_norm, eps)
    q, k, v = torch.split(F.linear(x, w_qkv), splits, dim=-1)             # ONE matmul (was three)
    q, gate = torch.chunk(q.view(B, 1, -1, 2 * D), 2, dim=-1)
    gate = gate.reshape(B, 1, -1)
    q = rms_norm(q, q_norm, eps).transpose(1, 2)                           # [B, H, 1, D]
    k = rms_norm(k.view(B, 1, -1, D), k_norm, eps).transpose(1, 2)         # [B, KVH, 1, D]
    v = v.view(B, 1, -1, D).transpose(1, 2)
    q, k = engine.apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v, gate


def attention_post(h, attn_out, gate, w_o, post_norm, w_gate_up, w_down, eps: float):
    """Output gate + o_proj + residual + MLP. Fixed shapes -> compilable."""
    B = h.shape[0]
    out = attn_out.transpose(1, 2).reshape(B, 1, -1) * torch.sigmoid(gate)
    h = h + F.linear(out, w_o)
    return mlp_block(h, post_norm, w_gate_up, w_down, eps)


def lm_head_argmax(h, final_norm, w_lm, eps: float):
    h = rms_norm(h, final_norm, eps)
    return F.linear(h[:, -1], w_lm).argmax(dim=-1, keepdim=True)




# --------------------------------------------------------------------------------------------- prefill
# Step 4b. The prompt (T tokens per sequence, B sequences) used to go through engine.forward, which none of
# the step-3 work had reached. Profiled at B=16, T=128 (bf16): 3.17 s, of which
#   MLP 1.41 s (matmul floor 1.36 s: compute-bound at ~2.7 TFLOPS, nothing to win)
#   DeltaNet 1.22 s = projections 0.57 s floor + HF's chunked delta rule 0.47 s + conv/norm/etc
#   attention 0.19 s, the 48 HF RMSNorms 0.17 s
# HF's chunked delta rule is ~4 ms/layer of real math (triangular solves + matmuls) and ~17 ms of
# elementwise passes over 16 MB fp32 tensors. torch.compile fuses those (21 -> 9 ms/layer).
# The rest: the same fused weights / F.rms_norm / SDPA as decode, compiled per (B, T) shape.

def deltanet_prefill(h, in_norm, w_in, conv_w, neg_A, dt_bias, norm_w, w_out, post_norm, w_gate_up, w_down,
                     splits: tuple, Hk: int, Hv: int, dk: int, dv: int, K: int, gn_eps: float, eps: float):
    """A whole Gated DeltaNet layer (+ its MLP) over T tokens, from an empty state. Same math as
    engine.deltanet. Returns new h, the conv state [B, C, K-1] and the recurrent state [B, Hv, dk, dv] fp32."""
    B, T, _ = h.shape
    x = rms_norm(h, in_norm, eps)
    mixed, z, b, a = torch.split(F.linear(x, w_in), splits, dim=-1)       # ONE matmul (was four)
    xin = F.pad(mixed.transpose(1, 2), (K - 1, 0))                         # [B, C, K-1+T], zero history
    conv = xin[:, :, -(K - 1):]
    mixed = F.silu(F.conv1d(xin, conv_w, groups=xin.shape[1])).transpose(1, 2)   # [B, T, C]
    q, k, v = torch.split(mixed, [Hk * dk, Hk * dk, Hv * dv], dim=-1)
    q, k, v = q.reshape(B, T, Hk, dk), k.reshape(B, T, Hk, dk), v.reshape(B, T, Hv, dv)
    beta = b.sigmoid()
    g = neg_A * F.softplus(a.float() + dt_bias)
    out, state = engine.torch_chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    out = out.to(h.dtype)                                                  # [B, T, Hv, dv]
    out = F.rms_norm(out.float(), (dv,), None, gn_eps).to(h.dtype) * norm_w   # gated RMSNorm, HF cast points
    out = (out * F.silu(z.reshape(B, T, Hv, dv).float())).to(h.dtype)
    h = h + F.linear(out.reshape(B, T, -1), w_out)
    return mlp_block(h, post_norm, w_gate_up, w_down, eps), conv.contiguous(), state.contiguous()


def attention_prefill_pre(h, in_norm, w_qkv, q_norm, k_norm, cos, sin, splits: tuple, D: int, eps: float):
    """attention_pre for T tokens. Returns q [B,H,T,D], k/v [B,KVH,T,D], gate [B,T,H*D]."""
    B, T, _ = h.shape
    x = rms_norm(h, in_norm, eps)
    q, k, v = torch.split(F.linear(x, w_qkv), splits, dim=-1)
    q, gate = torch.chunk(q.view(B, T, -1, 2 * D), 2, dim=-1)
    gate = gate.reshape(B, T, -1)
    q = rms_norm(q, q_norm, eps).transpose(1, 2)
    k = rms_norm(k.view(B, T, -1, D), k_norm, eps).transpose(1, 2)
    v = v.view(B, T, -1, D).transpose(1, 2)
    q, k = engine.apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v, gate


def attention_prefill_post(h, attn_out, gate, w_o, post_norm, w_gate_up, w_down, eps: float):
    B, T, _ = h.shape
    out = attn_out.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate)
    h = h + F.linear(out, w_o)
    return mlp_block(h, post_norm, w_gate_up, w_down, eps)


def final_hidden(h, final_norm, eps: float):
    return rms_norm(h, final_norm, eps)


@torch.inference_mode()
def prefill_hidden(model, input_ids, cache: FastCache, compiled: bool = True) -> torch.Tensor:
    """Run the whole prompt [B, T] (empty cache) and fill `cache`. Returns final-normed hidden [B, T, hidden]."""
    layers = prepare(model)
    kern = _kernels(compiled)
    m = model.model
    eps = m.norm.eps
    B, T = input_ids.shape
    assert cache.seen == 0 and T < cache.max_len
    h = m.embed_tokens(input_ids)
    cos, sin = cache.cos[:, :T], cache.sin[:, :T]
    for i, (layer, w) in enumerate(zip(m.layers, layers)):
        mx = w.mixer
        if isinstance(mx, DNWeights):
            dn = layer.linear_attn
            h, cache.conv[i], cache.state[i] = kern["dn_prefill"](
                h, w.in_norm, mx.w_in, mx.conv_w, mx.neg_A, mx.dt_bias, mx.norm_w, mx.out,
                w.post_norm, w.w_gate_up, w.w_down, mx.splits, dn.num_k_heads, dn.num_v_heads,
                dn.head_k_dim, dn.head_v_dim, dn.conv_kernel_size, dn.norm.variance_epsilon, eps)
        else:
            at = layer.self_attn
            q, k, v, gate = kern["attn_prefill_pre"](h, w.in_norm, mx.w_qkv, mx.q_norm, mx.k_norm, cos, sin,
                                                     mx.splits, at.head_dim, eps)
            cache.k[i][:, :, :T] = k                                       # straight into the prealloc cache
            cache.v[i][:, :, :T] = v
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=at.scaling, enable_gqa=True)
            h = kern["attn_prefill_post"](h, attn, gate, mx.o, w.post_norm, w.w_gate_up, w.w_down, eps)
    cache.seen = T
    return kern["final_hidden"](h, model._fast_final_norm, eps)


@torch.inference_mode()
def prefill(model, input_ids, cache: FastCache, compiled: bool = True) -> torch.Tensor:
    """Fast prompt processing. Returns the first generated token id, [B, 1], still on the device.
    The lm_head runs on the last position only (as in engine.forward)."""
    h = prefill_hidden(model, input_ids, cache, compiled)
    return F.linear(h[:, -1], model.lm_head.weight).argmax(dim=-1, keepdim=True)


# --------------------------------------------------------------------------------------------- chunked prefill
# Step 8 (long context). One-shot prefill of a 32k prompt would need a [32k x 32k] attention score matrix per head
# and a 512-chunk unrolled delta rule graph. Instead, read the prompt C tokens at a time: each chunk continues from
# the cache (DeltaNet state + conv window carried over, attention sees all earlier K/V), exactly like decode does,
# just C tokens per step instead of 1.

def deltanet_prefill_cont(h, conv, state, in_norm, w_in, conv_w, neg_A, dt_bias, norm_w, w_out, post_norm, w_gate_up,
                          w_down, splits: tuple, Hk: int, Hv: int, dk: int, dv: int, gn_eps: float, eps: float):
    """deltanet_prefill, but continuing from a previous conv window [B,C,K-1] and recurrent state [B,Hv,dk,dv]."""
    B, T, _ = h.shape
    x = rms_norm(h, in_norm, eps)
    mixed, z, b, a = torch.split(F.linear(x, w_in), splits, dim=-1)
    xin = torch.cat([conv, mixed.transpose(1, 2)], dim=-1)                 # [B, C, K-1+T]: real history, not zeros
    new_conv = xin[:, :, -conv.shape[-1]:]
    mixed = F.silu(F.conv1d(xin, conv_w, groups=xin.shape[1])).transpose(1, 2)
    q, k, v = torch.split(mixed, [Hk * dk, Hk * dk, Hv * dv], dim=-1)
    q, k, v = q.reshape(B, T, Hk, dk), k.reshape(B, T, Hk, dk), v.reshape(B, T, Hv, dv)
    beta = b.sigmoid()
    g = neg_A * F.softplus(a.float() + dt_bias)
    out, state = engine.torch_chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
    out = out.to(h.dtype)
    out = F.rms_norm(out.float(), (dv,), None, gn_eps).to(h.dtype) * norm_w
    out = (out * F.silu(z.reshape(B, T, Hv, dv).float())).to(h.dtype)
    h = h + F.linear(out.reshape(B, T, -1), w_out)
    return mlp_block(h, post_norm, w_gate_up, w_down, eps), new_conv.contiguous(), state.contiguous()


@torch.inference_mode()
def prefill_chunked(model, input_ids, cache: FastCache, chunk: int = 256, compiled: bool = True) -> torch.Tensor:
    """Read a long prompt [B, T] in chunks of `chunk` tokens. The first chunk is a normal prefill; later chunks
    continue from the cache. Returns the first generated token [B, 1] (same as `prefill`)."""
    layers = prepare(model)
    kern = _kernels(compiled)
    m = model.model
    eps = m.norm.eps
    B, T = input_ids.shape
    h_last = prefill_hidden(model, input_ids[:, :min(chunk, T)], cache, compiled)[:, -1]
    for start in range(chunk, T, chunk):
        ids = input_ids[:, start:start + chunk]
        C = ids.shape[1]
        pos = cache.seen
        h = m.embed_tokens(ids)
        cos, sin = cache.cos[:, pos:pos + C], cache.sin[:, pos:pos + C]
        mask = torch.ones(C, pos + C, dtype=torch.bool, device=ids.device).tril(diagonal=pos)
        for i, (layer, w) in enumerate(zip(m.layers, layers)):
            mx = w.mixer
            if isinstance(mx, DNWeights):
                dn = layer.linear_attn
                h, cache.conv[i], cache.state[i] = kern["dn_prefill_cont"](
                    h, cache.conv[i], cache.state[i], w.in_norm, mx.w_in, mx.conv_w, mx.neg_A, mx.dt_bias, mx.norm_w,
                    mx.out, w.post_norm, w.w_gate_up, w.w_down, mx.splits, dn.num_k_heads, dn.num_v_heads,
                    dn.head_k_dim, dn.head_v_dim, dn.norm.variance_epsilon, eps)
            else:
                at = layer.self_attn
                q, k, v, gate = kern["attn_prefill_pre"](h, w.in_norm, mx.w_qkv, mx.q_norm, mx.k_norm, cos, sin,
                                                         mx.splits, at.head_dim, eps)
                cache.k[i][:, :, pos:pos + C] = k
                cache.v[i][:, :, pos:pos + C] = v
                attn = F.scaled_dot_product_attention(q, cache.k[i][:, :, :pos + C], cache.v[i][:, :, :pos + C],
                                                      attn_mask=mask, scale=at.scaling, enable_gqa=True)
                h = kern["attn_prefill_post"](h, attn, gate, mx.o, w.post_norm, w.w_gate_up, w.w_down, eps)
        cache.seen += C
        h_last = kern["final_hidden"](h, model._fast_final_norm, eps)[:, -1]
    return F.linear(h_last, model.lm_head.weight).argmax(dim=-1, keepdim=True)


# Decode attention over a LONG cache (step 8 fix). Measured on the M4 (bf16, 8 q heads / 2 kv heads, D=256):
#   L=32k: SDPA(enable_gqa) 2.68 ms/layer vs 0.87 ms below, vs 0.67 ms to just read the 67 MB of K+V at 100 GB/s.
# SDPA's MPS decode path is far from bandwidth-bound at long L; one matmul per kv head (its 4 query heads as 4 rows)
# reads each key once. The math is HF's eager attention: scores in model dtype * scale, softmax in fp32, cast, @ V.
LONG_KV = 4096        # below this SDPA is as fast or faster (0.16 vs 0.19 ms at 1k)


def decode_attention(q, k, v, scale: float):
    """q [B,H,1,D], k/v [B,KVH,L,D] -> [B,H,1,D]. Single query token, attends to every cached key (no mask)."""
    B, H, _, D = q.shape
    KVH, L = k.shape[1], k.shape[2]
    if L < LONG_KV:
        return F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=True)
    qg = q.reshape(B, KVH, H // KVH, D)                                    # query heads grouped by their kv head
    w = torch.matmul(qg, k.transpose(-1, -2)) * scale                      # [B, KVH, G, L]
    w = torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(w, v).reshape(B, H, 1, D)


# --------------------------------------------------------------------------------------------- compile
_EAGER = dict(dn_pre=deltanet_pre, dn_post=deltanet_post, attn_pre=attention_pre, attn_post=attention_post,
              head=lm_head_argmax, dn_prefill=deltanet_prefill, attn_prefill_pre=attention_prefill_pre,
              attn_prefill_post=attention_prefill_post, final_hidden=final_hidden,
              dn_prefill_cont=deltanet_prefill_cont)
# prefill pieces may graph-break (e.g. around triangular solves); decode pieces must compile whole
_FULLGRAPH = {"dn_pre", "dn_post", "attn_pre", "attn_post", "head"}
_COMPILED = None


def _kernels(compiled: bool) -> dict:
    """The layer functions, eager or wrapped in torch.compile.

    We compile only the fixed-shape pieces. Two things stay outside the compiled graphs:
      - attention over the KV cache: its key length grows by one every token, and a changing shape
        would make dynamo recompile every step;
      - the delta-rule state update: on MPS it's our own Metal kernel (lab/metal_kernels.py), which
        torch.compile can't trace into.
    dynamic=False: every shape here is constant during decode (batch 1, one token), so we want fully
    specialized kernels. All 18 DeltaNet layers share the same compiled graphs (same shapes; the weights
    are arguments, not constants).
    emulate_precision_casts: by default inductor keeps a fused chain of bf16 ops in fp32 registers and
    rounds once at the end. That's *more* accurate, but it's not what eager does, so greedy tokens could
    drift from the "cached" reference. With this flag inductor rounds wherever eager would -> lossless.
    """
    global _COMPILED
    if not compiled:
        return _EAGER
    if _COMPILED is None:
        import torch._inductor.config as icfg
        icfg.emulate_precision_casts = True
        # one compiled graph per distinct (B, T): bench prompt, batch sizes, perplexity windows
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        _COMPILED = {k: torch.compile(f, dynamic=False, fullgraph=k in _FULLGRAPH) for k, f in _EAGER.items()}
    return _COMPILED


# --------------------------------------------------------------------------------------------- decode
@torch.inference_mode()
def decode_step(model, input_ids, cache: FastCache, compiled: bool = False, metal: bool = False) -> torch.Tensor:
    """One greedy decode step. input_ids: [B, 1] on device. Returns the next token [B, 1], still on device.

    compiled: run the fixed-shape layer pieces through torch.compile (fuses the small elementwise ops)
    metal:    use the hand-written Metal kernel for the delta-rule update (MPS only; else the matmul form)
    """
    layers = prepare(model)
    kern = _kernels(compiled)
    m = model.model
    eps = m.norm.eps
    pos = cache.seen
    h = m.embed_tokens(input_ids)                                          # [B, 1, hidden]
    cos, sin = cache.cos[:, pos:pos + 1], cache.sin[:, pos:pos + 1]        # table lookup, no kernel
    for i, (layer, w) in enumerate(zip(m.layers, layers)):
        mx = w.mixer
        if isinstance(mx, DNWeights):
            dn = layer.linear_attn
            q, k, v, g, beta, z, cache.conv[i] = kern["dn_pre"](
                h, cache.conv[i], w.in_norm, mx.w_in, mx.conv_w, mx.neg_A, mx.dt_bias,
                mx.splits, dn.num_k_heads, dn.num_v_heads, dn.head_k_dim, dn.head_v_dim, eps)
            if metal and metal_kernels.supported(dn.head_k_dim, dn.head_v_dim, h.device):
                out = metal_kernels.delta_rule_step_metal(q, k, v, g, beta, cache.state[i])
            else:
                out = delta_rule_step(q, k, v, g, beta, cache.state[i])
            h = kern["dn_post"](h, out, z, mx.norm_w, mx.out, w.post_norm, w.w_gate_up, w.w_down,
                                dn.norm.variance_epsilon, eps)
        else:
            at = layer.self_attn
            q, k, v, gate = kern["attn_pre"](h, w.in_norm, mx.w_qkv, mx.q_norm, mx.k_norm, cos, sin,
                                             mx.splits, at.head_dim, eps)
            # preallocated KV: write one slot (no torch.cat), attend over the filled prefix (a view)
            cache.k[i][:, :, pos:pos + 1] = k
            cache.v[i][:, :, pos:pos + 1] = v
            # fused attention kernel. enable_gqa: the 8 query heads read the 2 kv heads directly (no
            # repeat_interleave copy of K/V). One query token sees every cached key, so no mask.
            attn = decode_attention(q, cache.k[i][:, :, :pos + 1], cache.v[i][:, :, :pos + 1], at.scaling)
            h = kern["attn_post"](h, attn, gate, mx.o, w.post_norm, w.w_gate_up, w.w_down, eps)
    cache.seen += 1
    return kern["head"](h, model._fast_final_norm, model.lm_head.weight, eps)
