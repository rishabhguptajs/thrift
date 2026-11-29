"""Step 6: continuous batching. Many users, different prompt lengths, joining and leaving at any time.

Step 4's static batching starts B prompts together and finishes them together: every prompt must have the same
length, a short reply waits for the longest one in its batch, and a new request waits for the whole batch.

Here the server has S "slots" (rows of one big batch). Each slot owns its own:
  - KV rows in the 6 attention layers, and its OWN position (so prompts of any length can sit side by side),
  - DeltaNet recurrent + conv state (a fixed ~20 MB per slot in bf16, whatever the conversation length).
Every step:
  1. admit: a waiting request reads its prompt ALONE (fast prefill, batch 1), and the resulting state is copied
     into a free slot. The other users just wait that one prefill out (no chunked prefill here).
  2. decode: ONE step for all S slots together (one weight read -> up to S tokens). Free slots compute junk that is
     never read: their state is overwritten on the next admit.
  3. evict: a request that reached its length frees its slot right away for the next one in line.

Per-slot positions are the only change to the step-3 decode math: RoPE uses each row's own position, K/V go to each
row's own slot index, and attention masks out keys past each row's own length.
"""
import time
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from lab import fast, metal_kernels
from lab.fast import DNWeights, FastCache, prepare
from lab.generate import sync


@dataclass
class Request:
    prompt: torch.Tensor           # [T] token ids
    max_new: int
    rid: int = 0
    arrival: float = 0.0           # seconds after the server's start (for simulated traffic)
    tokens: list = field(default_factory=list)
    t_first: float | None = None   # absolute time.perf_counter() values
    t_done: float | None = None
    t_arrive: float | None = None


@torch.inference_mode()
def decode_step_rows(model, input_ids, cache: FastCache, pos: torch.Tensor, max_pos: int,
                     compiled: bool = True, metal: bool = True) -> torch.Tensor:
    """fast.decode_step, but every row has its own position. input_ids [S, 1], pos [S] (device, long),
    max_pos = max(pos) (host int, sizes the attention window). Returns next tokens [S, 1]."""
    layers = prepare(model)
    kern = fast._kernels(compiled)
    m = model.model
    eps = m.norm.eps
    S = input_ids.shape[0]
    rows = torch.arange(S, device=input_ids.device)
    h = m.embed_tokens(input_ids)
    cos, sin = cache.cos[0, pos][:, None], cache.sin[0, pos][:, None]       # [S, 1, rot]: each row's own angle
    L = max_pos + 1
    mask = (torch.arange(L, device=pos.device)[None, :] <= pos[:, None])[:, None, None, :]   # [S,1,1,L]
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
                out = fast.delta_rule_step(q, k, v, g, beta, cache.state[i])
            h = kern["dn_post"](h, out, z, mx.norm_w, mx.out, w.post_norm, w.w_gate_up, w.w_down,
                                dn.norm.variance_epsilon, eps)
        else:
            at = layer.self_attn
            q, k, v, gate = kern["attn_pre"](h, w.in_norm, mx.w_qkv, mx.q_norm, mx.k_norm, cos, sin,
                                             mx.splits, at.head_dim, eps)
            cache.k[i][rows, :, pos] = k[:, :, 0]                          # row r writes at its own pos[r]
            cache.v[i][rows, :, pos] = v[:, :, 0]
            attn = F.scaled_dot_product_attention(q, cache.k[i][:, :, :L], cache.v[i][:, :, :L],
                                                  attn_mask=mask, scale=at.scaling, enable_gqa=True)
            h = kern["attn_post"](h, attn, gate, mx.o, w.post_norm, w.w_gate_up, w.w_down, eps)
    return kern["head"](h, model._fast_final_norm, model.lm_head.weight, eps)


class Server:
    """A tiny continuous-batching server (greedy, no EOS: each request generates exactly max_new tokens).

    static=True turns it into step-4-style static batching with the same code: new requests are only admitted
    when ALL slots are free, i.e. a batch starts together and the next batch waits for its slowest member.
    """

    def __init__(self, model, slots: int = 8, max_len: int = 1024, compiled: bool = True, metal: bool = True,
                 static: bool = False):
        prepare(model)
        self.model, self.S, self.max_len = model, slots, max_len
        self.compiled, self.metal, self.static = compiled, metal, static
        self.dev = model.lm_head.weight.device
        self.cache = FastCache.empty(model, max_len, self.dev, batch=slots)
        # DeltaNet state / conv buffers for all slots (FastCache.empty leaves them None until a prefill)
        for i, layer in enumerate(model.model.layers):
            if layer.block_type == "linear_attention":
                dn = layer.linear_attn
                C = 2 * dn.num_k_heads * dn.head_k_dim + dn.num_v_heads * dn.head_v_dim
                self.cache.state[i] = torch.zeros(slots, dn.num_v_heads, dn.head_k_dim, dn.head_v_dim,
                                                  device=self.dev, dtype=torch.float32)
                self.cache.conv[i] = torch.zeros(slots, C, dn.conv_kernel_size - 1, device=self.dev,
                                                 dtype=model.dtype)
        self.pos = [0] * slots                       # host copy of each slot's position
        self.next_tok = torch.zeros(slots, 1, dtype=torch.long, device=self.dev)
        self.slot = [None] * slots                   # Request in each slot, or None
        self.queue: deque = deque()
        self.done: list = []
        self.steps = 0
        self.t0 = None

    def submit(self, req: Request):
        self.queue.append(req)

    @torch.inference_mode()
    def _admit(self, req: Request, s: int):
        """Prefill the prompt alone, then copy its state into slot s."""
        T = req.prompt.shape[0]
        assert T + req.max_new <= self.max_len
        tmp = FastCache.empty(self.model, T + 1, self.dev, batch=1)
        nxt = fast.prefill(self.model, req.prompt[None].to(self.dev), tmp, compiled=self.compiled)   # [1, 1]
        c = self.cache
        for i in range(len(c.state)):
            if tmp.k[i] is not None:
                c.k[i][s, :, :T] = tmp.k[i][0, :, :T]
                c.v[i][s, :, :T] = tmp.v[i][0, :, :T]
            else:
                c.state[i][s] = tmp.state[i][0]
                c.conv[i][s] = tmp.conv[i][0]
        self.next_tok[s] = nxt[0]
        self.pos[s] = T
        req.tokens.append(nxt.item())
        req.t_first = time.perf_counter()
        self.slot[s] = req
        if len(req.tokens) >= req.max_new:
            self._finish(s)

    def _finish(self, s: int):
        req = self.slot[s]
        req.t_done = time.perf_counter()
        self.done.append(req)
        self.slot[s] = None
        self.pos[s] = 0

    def _arrived(self, req: Request) -> bool:
        return time.perf_counter() - self.t0 >= req.arrival

    @torch.inference_mode()
    def step(self) -> bool:
        """Admit what fits, then one decode step for everyone. Returns False when there's nothing left to do."""
        if self.t0 is None:
            self.t0 = time.perf_counter()
        free = [s for s in range(self.S) if self.slot[s] is None]
        if not self.static or len(free) == self.S:
            while free and self.queue and self._arrived(self.queue[0]):
                req = self.queue.popleft()
                req.t_arrive = self.t0 + req.arrival
                self._admit(req, free.pop(0))
                free = [s for s in range(self.S) if self.slot[s] is None]
        active = [s for s in range(self.S) if self.slot[s] is not None]
        if not active:
            if not self.queue:
                return False
            time.sleep(0.001)                        # idle until the next simulated arrival
            return True
        pos = torch.tensor(self.pos, device=self.dev)
        self.next_tok = decode_step_rows(self.model, self.next_tok, self.cache, pos, max(self.pos),
                                         self.compiled, self.metal)
        toks = self.next_tok[:, 0].tolist()          # syncs
        self.steps += 1
        for s in active:
            self.pos[s] += 1
            self.slot[s].tokens.append(toks[s])
            if len(self.slot[s].tokens) >= self.slot[s].max_new:
                self._finish(s)
        return True

    def run(self) -> list:
        while self.step():
            pass
        sync(self.dev)
        return sorted(self.done, key=lambda r: r.rid)
