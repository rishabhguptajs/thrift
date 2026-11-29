"""Step 5: speculative decoding (lossless, greedy).

Decode is memory-bound: one step reads all 3.76 GB of weights to produce ONE token. Checking several tokens
in one pass costs about the same (the matmuls get M=k+1 rows instead of 1; the weight read is shared).
So: a cheap drafter guesses k tokens, the 2B checks [pending, d1..dk] in ONE pass, and we keep every guess
up to the first one the 2B disagrees with, plus the 2B's own token at that spot. Every emitted token is the
2B's argmax given the tokens before it, so the output is the same as plain greedy decoding.

The Qwen3.5-specific part is ROLLBACK. Attention layers are easy: rejected tokens' K/V sit past `seen` and get
overwritten later. The 18 DeltaNet layers keep ONE running state matrix per head; once a wrong guess is folded
in, it can't be subtracted out. So the verify pass runs the delta rule token by token into a snapshot buffer
(state after token 0, after token 1, ...), and after acceptance we copy back the snapshot of the last kept
token. Conv state: keep the window of raw inputs, slice the last K-1 kept ones.

Drafter: the MTP ("multi-token prediction") head that ships in the checkpoint (HF skips it on load): one
gated-attention layer + MLP that takes [embedding of token t+1, 2B's final hidden at t] and predicts t+2.
Chained on its own output for further guesses. It shares the 2B's embedding and lm_head.
"""
import glob
import os
import time

import torch
import torch.nn.functional as F

from lab import fast, metal_kernels
from lab.fast import AttnWeights, DNWeights, FastCache, LayerWeights, _norm_w, prepare, rms_norm
from lab.generate import sync


# --------------------------------------------------------------------------------------------- verify pass
def deltanet_verify_pre(h, conv, in_norm, w_in, conv_w, neg_A, dt_bias,
                        splits: tuple, Hk: int, Hv: int, dk: int, dv: int, eps: float):
    """fast.deltanet_pre for T tokens continuing from `conv`. Returns per-token q,k [B,T,Hv,dk], v [B,T,Hv,dv],
    g, beta [B,T,Hv] (fp32), z, and xin = [old K-1 inputs | T new] so the conv state can be cut at any length."""
    B, T, _ = h.shape
    x = rms_norm(h, in_norm, eps)
    mixed, z, b, a = torch.split(F.linear(x, w_in), splits, dim=-1)
    xin = torch.cat([conv, mixed.transpose(1, 2)], dim=-1)                 # [B, C, K-1+T]
    mixed = F.silu(F.conv1d(xin, conv_w, groups=xin.shape[1])).transpose(1, 2).float()   # [B, T, C]
    qk = mixed[..., :2 * Hk * dk].reshape(B, T, 2, Hk, dk)
    qk = qk * torch.rsqrt((qk * qk).sum(-1, keepdim=True) + 1e-6)
    q, k = qk[:, :, 0], qk[:, :, 1]
    q = q / (dk ** 0.5)
    v = mixed[..., 2 * Hk * dk:].reshape(B, T, Hv, dv)
    if Hk != Hv:
        q = q.repeat_interleave(Hv // Hk, dim=2)
        k = k.repeat_interleave(Hv // Hk, dim=2)
    beta = b.sigmoid().float()
    g = neg_A * F.softplus(a.float() + dt_bias)
    return q, k, v, g, beta, z, xin


def deltanet_verify_post(h, out, z, norm_w, w_out, post_norm, w_gate_up, w_down, gn_eps: float, eps: float):
    """fast.deltanet_post for T tokens. out: [B, T, Hv, dv] fp32."""
    B, T, Hv, dv = out.shape
    out = out.to(h.dtype)
    out = F.rms_norm(out.float(), (dv,), None, gn_eps).to(h.dtype) * norm_w
    out = (out * F.silu(z.reshape(B, T, Hv, dv).float())).to(h.dtype)
    h = h + F.linear(out.reshape(B, T, -1), w_out)
    return fast.mlp_block(h, post_norm, w_gate_up, w_down, eps)


_EAGER = dict(dn_pre=deltanet_verify_pre, dn_post=deltanet_verify_post)
_COMPILED = None


def _kernels(compiled: bool) -> dict:
    global _COMPILED
    base = fast._kernels(compiled)                    # also sets inductor flags (precision casts, cache size)
    if not compiled:
        return {**base, **{"v_" + k: f for k, f in _EAGER.items()}}
    if _COMPILED is None:
        _COMPILED = {"v_" + k: torch.compile(f, dynamic=False) for k, f in _EAGER.items()}
    return {**base, **_COMPILED}


def causal_mask(pos: int, T: int, device):
    """[T, pos+T] bool: query t (absolute position pos+t) sees keys 0..pos+t."""
    return torch.ones(T, pos + T, dtype=torch.bool, device=device).tril(diagonal=pos)


class Snapshots:
    """Per DeltaNet layer: the state after each of the T verified tokens, and the conv input window."""

    def __init__(self, cache: FastCache, T: int):
        self.state = [None if s is None else torch.empty((T, *s.shape), device=s.device, dtype=s.dtype)
                      for s in cache.state]
        self.xin = [None] * len(cache.state)


@torch.inference_mode()
def verify_hidden(model, ids, cache: FastCache, snaps: Snapshots, compiled=True, metal=True) -> torch.Tensor:
    """Run T tokens [1, T] through the 2B starting at cache.seen, in ONE pass. Writes K/V for all T,
    leaves the DeltaNet states untouched (the per-token states go into `snaps`; `commit` picks one).
    Returns the final-normed hidden [1, T, hidden]."""
    layers = prepare(model)
    kern = _kernels(compiled)
    m = model.model
    eps = m.norm.eps
    B, T = ids.shape
    pos = cache.seen
    assert pos + T <= cache.max_len
    h = m.embed_tokens(ids)
    cos, sin = cache.cos[:, pos:pos + T], cache.sin[:, pos:pos + T]
    mask = causal_mask(pos, T, ids.device)
    for i, (layer, w) in enumerate(zip(m.layers, layers)):
        mx = w.mixer
        if isinstance(mx, DNWeights):
            dn = layer.linear_attn
            q, k, v, g, beta, z, snaps.xin[i] = kern["v_dn_pre"](
                h, cache.conv[i], w.in_norm, mx.w_in, mx.conv_w, mx.neg_A, mx.dt_bias,
                mx.splits, dn.num_k_heads, dn.num_v_heads, dn.head_k_dim, dn.head_v_dim, eps)
            use_metal = metal and metal_kernels.supported(dn.head_k_dim, dn.head_v_dim, h.device)
            step = metal_kernels.delta_rule_step_metal if use_metal else fast.delta_rule_step
            buf, prev, outs = snaps.state[i], cache.state[i], []
            for t in range(T):                 # the recurrence itself is sequential; the matmuls above are not
                buf[t].copy_(prev)
                outs.append(step(q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t], buf[t]))
                prev = buf[t]
            h = kern["v_dn_post"](h, torch.stack(outs, dim=1), z, mx.norm_w, mx.out, w.post_norm,
                                  w.w_gate_up, w.w_down, dn.norm.variance_epsilon, eps)
        else:
            at = layer.self_attn
            q, k, v, gate = kern["attn_prefill_pre"](h, w.in_norm, mx.w_qkv, mx.q_norm, mx.k_norm, cos, sin,
                                                     mx.splits, at.head_dim, eps)
            cache.k[i][:, :, pos:pos + T] = k
            cache.v[i][:, :, pos:pos + T] = v
            attn = F.scaled_dot_product_attention(q, cache.k[i][:, :, :pos + T], cache.v[i][:, :, :pos + T],
                                                  attn_mask=mask, scale=at.scaling, enable_gqa=True)
            h = kern["attn_prefill_post"](h, attn, gate, mx.o, w.post_norm, w.w_gate_up, w.w_down, eps)
    return kern["final_hidden"](h, model._fast_final_norm, eps)


def commit(cache: FastCache, snaps: Snapshots, n: int, conv_k: int):
    """Keep the first n verified tokens: DeltaNet state = snapshot after token n-1, conv = last K-1 kept inputs.
    Attention needs nothing: K/V past `seen` are simply overwritten by later steps."""
    for i, s in enumerate(cache.state):
        if s is not None:
            s.copy_(snaps.state[i][n - 1])
            cache.conv[i] = snaps.xin[i][:, :, n:n + conv_k - 1].contiguous()
    cache.seen += n


# --------------------------------------------------------------------------------------------- MTP drafter
def _checkpoint_file(model) -> str:
    path = model.config._name_or_path
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download
        path = snapshot_download(path, allow_patterns=["*.safetensors", "*.json"])
    return path


def load_mtp_tensors(model) -> dict:
    from safetensors import safe_open
    out = {}
    for f in glob.glob(os.path.join(_checkpoint_file(model), "*.safetensors")):
        with safe_open(f, "pt") as s:
            out.update({k[len("mtp."):]: s.get_tensor(k) for k in s.keys() if k.startswith("mtp.")})
    assert out, "no mtp.* weights in the checkpoint"
    return out


class MTPDrafter:
    """The checkpoint's multi-token-prediction head as a drafter (layout as in vLLM's qwen3_next_mtp):
        x = fc([pre_fc_norm_embedding(embed(tok_{t+1})) | pre_fc_norm_hidden(h_t)])
        x = one gated-attention decoder layer (own KV cache, position t)
        h'_t = norm(x)  ->  lm_head -> guess for tok_{t+2};   h'_t is also the "hidden" for the next guess.
    h_t is the 2B's final-normed hidden state.

    draft_vocab: score only the first N vocab rows when guessing. The lm_head is 1 GB = ~10 ms per guess,
    more than the whole MTP layer. Lower token ids are the more common merges, so a prefix of the vocab covers
    most real tokens; a token outside it just can't be guessed (the 2B still decides). Lossless either way.
    """

    def __init__(self, model, tensors: dict | None = None, draft_vocab: int | None = None):
        prepare(model)
        t = tensors if tensors is not None else load_mtp_tensors(model)
        dev, dt = model.lm_head.weight.device, model.dtype
        cfg = model.config
        g = lambda k: t[k].to(device=dev, dtype=dt)                         # noqa: E731
        nw = lambda k: (1.0 + t[k].float()).to(dev).contiguous()            # noqa: E731
        L = "layers.0."
        q, k, v = g(L + "self_attn.q_proj.weight"), g(L + "self_attn.k_proj.weight"), g(L + "self_attn.v_proj.weight")
        self.lw = LayerWeights(
            in_norm=nw(L + "input_layernorm.weight"), post_norm=nw(L + "post_attention_layernorm.weight"),
            w_gate_up=torch.cat([g(L + "mlp.gate_proj.weight"), g(L + "mlp.up_proj.weight")]),
            w_down=g(L + "mlp.down_proj.weight"),
            mixer=AttnWeights(w_qkv=torch.cat([q, k, v]), splits=(q.shape[0], k.shape[0], v.shape[0]),
                              q_norm=nw(L + "self_attn.q_norm.weight"), k_norm=nw(L + "self_attn.k_norm.weight"),
                              o=g(L + "self_attn.o_proj.weight")))
        self.fc = g("fc.weight")
        self.norm_emb, self.norm_hid, self.norm = nw("pre_fc_norm_embedding.weight"), nw("pre_fc_norm_hidden.weight"), nw("norm.weight")
        self.embed = model.model.embed_tokens
        self.w_lm = model.lm_head.weight if not draft_vocab else model.lm_head.weight[:draft_vocab]
        self.D = cfg.head_dim
        self.kvh = cfg.num_key_value_heads
        self.scaling = self.D ** -0.5
        self.eps = cfg.rms_norm_eps
        self.k = self.v = None

    def reset(self, cache: FastCache):
        shape = (1, self.kvh, cache.max_len, self.D)
        dev, dt = self.fc.device, self.fc.dtype
        self.k, self.v = torch.zeros(shape, device=dev, dtype=dt), torch.zeros(shape, device=dev, dtype=dt)
        self.cos, self.sin = cache.cos, cache.sin

    def forward(self, h_main, tok, pos: int, kern):
        """n pairs (h_main [1,n,H], tok [1,n]) at positions pos..pos+n-1. Returns (h' [1,n,H], guess [1,1])."""
        n = tok.shape[1]
        e = self.embed(tok)
        x = F.linear(torch.cat([rms_norm(e, self.norm_emb, self.eps), rms_norm(h_main, self.norm_hid, self.eps)], -1),
                     self.fc)
        w, mx = self.lw, self.lw.mixer
        q, k, v, gate = kern["attn_prefill_pre"](x, w.in_norm, mx.w_qkv, mx.q_norm, mx.k_norm,
                                                 self.cos[:, pos:pos + n], self.sin[:, pos:pos + n],
                                                 mx.splits, self.D, self.eps)
        self.k[:, :, pos:pos + n] = k
        self.v[:, :, pos:pos + n] = v
        attn = F.scaled_dot_product_attention(q, self.k[:, :, :pos + n], self.v[:, :, :pos + n],
                                              attn_mask=causal_mask(pos, n, tok.device) if n > 1 else None,
                                              scale=self.scaling, enable_gqa=True)
        x = kern["attn_prefill_post"](x, attn, gate, mx.o, w.post_norm, w.w_gate_up, w.w_down, self.eps)
        hn = rms_norm(x, self.norm, self.eps)
        return hn, F.linear(hn[:, -1], self.w_lm).argmax(dim=-1, keepdim=True)

    def propose(self, h_main, next_tok, pos: int, k: int, kern):
        """h_main [1,n,H]: the 2B's hidden at positions pos..pos+n-1; next_tok [1,n]: the token after each
        (the last one is the pending token). Returns k guesses [1, k] for the tokens after the pending one."""
        n = next_tok.shape[1]
        hn, d = self.forward(h_main, next_tok, pos, kern)
        guesses = [d]
        for j in range(1, k):
            hn, d = self.forward(hn[:, -1:], d, pos + n + j - 1, kern)
            guesses.append(d)
        return torch.cat(guesses, dim=1)


# --------------------------------------------------------------------------------------------- generate
@torch.inference_mode()
def generate_spec(model, input_ids, max_new_tokens: int, k: int = 2, drafter=None, draft_vocab: int | None = None,
                  compiled: bool = True, metal: bool = True):
    """Greedy speculative decoding, batch 1. Returns (tokens, timings) like the other generators; each verify
    round's wall time is split evenly over the tokens it emitted. Stats in generate_spec.last_stats."""
    assert input_ids.shape[0] == 1, "speculative decoding here is batch 1"
    device = input_ids.device
    kern = _kernels(compiled)
    if drafter is None:
        key = ("mtp", draft_vocab)
        if getattr(model, "_spec_drafter_key", None) != key:
            model._spec_drafter, model._spec_drafter_key = MTPDrafter(model, draft_vocab=draft_vocab), key
        drafter = model._spec_drafter
    T0 = input_ids.shape[1]
    conv_k = next(l.linear_attn.conv_kernel_size for l in model.model.layers if l.block_type == "linear_attention")
    timings, out, accepted = [], [], []

    t0 = time.perf_counter()
    cache = FastCache.empty(model, T0 + max_new_tokens + k + 2, device)
    hp = fast.prefill_hidden(model, input_ids, cache, compiled=compiled)
    pending = F.linear(hp[:, -1], model.lm_head.weight).argmax(dim=-1, keepdim=True)    # [1, 1]
    snaps = Snapshots(cache, k + 1)
    drafter.reset(cache)
    guesses = drafter.propose(hp, torch.cat([input_ids[:, 1:], pending], dim=1), 0, k, kern)
    out.append(pending.item())                                              # syncs
    timings.append(time.perf_counter() - t0)

    while len(out) < max_new_tokens:
        t0 = time.perf_counter()
        pos = cache.seen
        h = verify_hidden(model, torch.cat([pending, guesses], dim=1), cache, snaps, compiled, metal)
        y = F.linear(h[0], model.lm_head.weight).argmax(dim=-1)            # [k+1]: the 2B's pick after each input
        both = torch.cat([y, guesses[0]]).tolist()                          # one sync for both
        yl, gl = both[:k + 1], both[k + 1:]
        a = 0
        while a < k and gl[a] == yl[a]:
            a += 1
        emitted = gl[:a] + [yl[a]]                                          # a accepted guesses + the 2B's own
        commit(cache, snaps, a + 1, conv_k)
        pending = y[a:a + 1].view(1, 1)
        if len(out) + len(emitted) < max_new_tokens:                        # (skip guessing after the last round)
            guesses = drafter.propose(h[:, :a + 1], torch.cat([guesses[:, :a], pending], dim=1), pos, k, kern)
        sync(device)
        dt = time.perf_counter() - t0
        out += emitted
        timings += [dt / len(emitted)] * len(emitted)
        accepted.append(a)

    out, timings = out[:max_new_tokens], timings[:max_new_tokens]
    generate_spec.last_cache = cache
    generate_spec.last_stats = {"k": k, "rounds": len(accepted),
                                "accept_rate": sum(accepted) / (k * len(accepted)) if accepted else 0.0,
                                "tokens_per_round": (len(out) - 1) / max(1, len(accepted)),
                                "accepted": accepted}
    return out, timings
