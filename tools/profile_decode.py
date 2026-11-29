"""Step 3, part 1: WHERE does a bf16 decode step spend its time?

    uv run python tools/profile_decode.py                     # profile the step-2 path ("cached")
    uv run python tools/profile_decode.py --engine fast       # profile the step-3 path
    uv run python tools/profile_decode.py --compare           # A/B all variants in one process (~5 min)

What it measures (all after a 128-token prefill, decoding single tokens):

  A. wall time per token, the way bench.py measures it (forward + argmax + sync + .item()).
  B. CPU-only time per token: how long Python + PyTorch take just to *enqueue* the GPU work.
     MPS is asynchronous: ops are recorded into Metal command buffers and the call returns.
     If B is close to A, we're bound by Python/dispatch overhead, not by the GPU.
  C. pipelined time per token: run N decode steps with NO sync in between, then sync once.
     The CPU can run ahead of the GPU, so this ~= max(CPU time, GPU time) per token.
  D. op count per decode step (aten ops dispatched). Every non-view op is at least one Metal kernel,
     and even a kernel that adds two 2048-vectors costs ~5 us of GPU time.
  E. per-component breakdown (sync after each piece — adds sync overhead, so look at proportions).
  F. "pure weight streaming": time just the matmuls of one token with their real shapes, back to back.
     That's roughly the floor for this hardware with PyTorch's matmul kernels.

--compare alternates the variants in one process (round 0 = warmup), because on a fanless laptop the
thermal state drifts between separate runs by more than some of the effects we're measuring.

Findings for the step-2 path (bf16, M4, prompt 128) are written up in README.md ("Step 3").
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import build_prompt  # noqa: E402
from lab import engine  # noqa: E402
from lab.generate import sync  # noqa: E402
from lab.model import load  # noqa: E402


VIEW_OPS = {"view", "reshape", "slice", "select", "unsqueeze", "squeeze", "transpose", "chunk", "split",
            "split_with_sizes", "expand", "t", "as_strided", "detach", "alias", "_unsafe_view", "permute",
            "_reshape_alias", "unbind"}


class OpCounter(TorchDispatchMode):
    """Counts every aten op that reaches the dispatcher (i.e. every kernel PyTorch launches)."""

    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[str(func.overloadpacket.__name__)] += 1
        return func(*args, **(kwargs or {}))


def ms(x):
    return f"{x * 1e3:7.2f} ms"


# the step-3 engine with its optimizations switched on/off, for ablations
FAST_FLAGS = {
    "fast_eager": dict(compiled=False, metal=False),   # hand-fused eager code only
    "eager+metal": dict(compiled=False, metal=True),
    "compiled": dict(compiled=True, metal=False),
    "fast": dict(compiled=True, metal=True),           # what the "fast" generator uses
}


def make_step(name, model, cache):
    """Return step(next_id) -> next_id (on device) for the chosen engine."""
    if name == "cached":
        def step(nid):
            return engine.forward(model, nid, cache)[:, -1, :].argmax(-1, keepdim=True)
    else:
        from lab import fast
        def step(nid):
            return fast.decode_step(model, nid, cache, **FAST_FLAGS[name])
    return step


def fresh_cache(name, model, prompt, max_len):
    if name == "cached":
        cache = engine.Cache.empty(len(model.model.layers))
        nid = engine.forward(model, prompt, cache)[:, -1, :].argmax(-1, keepdim=True)
    else:
        from lab import fast
        cache = fast.FastCache.empty(model, max_len=max_len, device=prompt.device)
        nid = fast.prefill(model, prompt, cache)
    sync(prompt.device)
    return cache, nid


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--engine", default="cached", choices=["cached", *FAST_FLAGS])
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--compare", action="store_true",
                    help="interleave cached / fast / matmuls-only blocks in one process (fair under heat drift)")
    a = ap.parse_args()
    if a.compare:
        return compare(a)

    model, tok, dev = load(dtype=a.dtype)
    prompt = build_prompt(tok, 128, dev)
    N = a.steps
    max_len = 128 + 3 * N + 8

    # warmup (Metal shader compilation, allocator)
    cache, nid = fresh_cache(a.engine, model, prompt, max_len)
    step = make_step(a.engine, model, cache)
    for _ in range(8):
        nid = step(nid)
    sync(dev)

    # ---- A. per-token wall time, synced every token (what bench.py does)
    cache, nid = fresh_cache(a.engine, model, prompt, max_len)
    step = make_step(a.engine, model, cache)
    t = []
    for _ in range(N):
        t0 = time.perf_counter()
        nid = step(nid)
        sync(dev)
        nid.item()
        t.append(time.perf_counter() - t0)
    A = sorted(t)[len(t) // 2]
    print(f"A. synced wall time / token       {ms(A)}   ({1 / A:.1f} tok/s)")

    # ---- B. CPU enqueue time only (sync excluded from the timer)
    t = []
    for _ in range(N):
        sync(dev)
        t0 = time.perf_counter()
        nid = step(nid)
        t.append(time.perf_counter() - t0)
    sync(dev)
    B = sorted(t)[len(t) // 2]
    print(f"B. CPU time to enqueue one token  {ms(B)}   (Python + dispatch; GPU runs behind it)")

    # ---- C. pipelined: N steps, one sync at the end
    sync(dev)
    t0 = time.perf_counter()
    for _ in range(N):
        nid = step(nid)
    sync(dev)
    C = (time.perf_counter() - t0) / N
    print(f"C. pipelined time / token         {ms(C)}   ({1 / C:.1f} tok/s)  ~= max(CPU, GPU)")

    # ---- D. op count (a dispatch-mode counter can't see inside torch.compile'd graphs)
    if FAST_FLAGS.get(a.engine, {}).get("compiled"):
        from torch._inductor import metrics
        print(f"D. (compiled) inductor generated {metrics.generated_kernel_count} fused kernels in total for "
              f"the 5 compiled layer graphs; matmuls/SDPA/conv stay aten kernels")
    else:
        with OpCounter() as oc:
            nid = step(nid)
        sync(dev)
        total = sum(oc.ops.values())
        kernels = sum(n for k, n in oc.ops.items() if k not in VIEW_OPS)
        print(f"D. aten ops per decode step: {total}  (of which non-view, i.e. ~GPU kernels: {kernels})")
        for name, n in oc.ops.most_common(15):
            print(f"     {name:28s} {n}")

    # ---- E. component breakdown (only for the reference engine; it's a straight copy of engine.forward)
    if a.engine == "cached":
        cache, nid = fresh_cache(a.engine, model, prompt, max_len)
        m = model.model
        acc = Counter()
        reps = 16
        for _ in range(reps):
            def tick(key, t0):
                sync(dev)
                t1 = time.perf_counter()
                acc[key] += t1 - t0
                return t1

            sync(dev)
            t0 = time.perf_counter()
            h = m.embed_tokens(nid)
            pos = torch.full((3, 1, 1), cache.seen, device=dev)
            cos, sin = m.rotary_emb(h, pos)
            t0 = tick("embed+rope", t0)
            for i, layer in enumerate(m.layers):
                lc = cache.layers[i]
                r = h
                h = layer.input_layernorm(h)
                t0 = tick("rmsnorm (x48 +1)", t0)
                if layer.block_type == "linear_attention":
                    h = engine.deltanet(layer.linear_attn, h, lc)
                    t0 = tick("deltanet mixer (x18)", t0)
                else:
                    h = engine.attention(layer.self_attn, h, cos, sin, lc, cache.seen)
                    t0 = tick("attention mixer (x6)", t0)
                h = r + h
                x = layer.post_attention_layernorm(h)
                t0 = tick("rmsnorm (x48 +1)", t0)
                h = h + layer.mlp(x)
                t0 = tick("mlp (x24)", t0)
            h = m.norm(h)
            t0 = tick("rmsnorm (x48 +1)", t0)
            logits = model.lm_head(h)
            t0 = tick("lm_head", t0)
            nid = logits[:, -1].argmax(-1, keepdim=True)
            t0 = tick("argmax", t0)
            cache.seen += 1
        tot = sum(acc.values())
        print(f"E. component breakdown, synced after each piece ({ms(tot / reps)} total, inflated by syncs)")
        for k, v in sorted(acc.items(), key=lambda kv: -kv[1]):
            print(f"     {k:24s} {ms(v / reps)}  {100 * v / tot:5.1f}%")

    # ---- F. pure weight streaming: every Linear of the decoder + lm_head, 1 token, back to back
    lins = [mod for mod in model.modules() if isinstance(mod, torch.nn.Linear)]
    nbytes = sum(mod.weight.numel() * mod.weight.element_size() for mod in lins)
    xs = {mod.in_features: torch.randn(1, 1, mod.in_features, device=dev, dtype=model.dtype) for mod in lins}
    for _ in range(3):
        for mod in lins:
            mod(xs[mod.in_features])
    sync(dev)
    reps = 10
    t0 = time.perf_counter()
    for _ in range(reps):
        for mod in lins:
            mod(xs[mod.in_features])
    sync(dev)
    F_ = (time.perf_counter() - t0) / reps
    lm = model.lm_head
    t0 = time.perf_counter()
    for _ in range(reps):
        lm(xs[lm.in_features])
    sync(dev)
    F_lm = (time.perf_counter() - t0) / reps
    print(f"F. all {len(lins)} matmuls alone: {ms(F_)} for {nbytes / 1e9:.2f} GB "
          f"-> {nbytes / F_ / 1e9:.0f} GB/s  ({1 / F_:.1f} tok/s ceiling with these kernels)")
    print(f"   of which lm_head: {ms(F_lm)} for {lm.weight.numel() * lm.weight.element_size() / 1e9:.2f} GB "
          f"-> {lm.weight.numel() * lm.weight.element_size() / F_lm / 1e9:.0f} GB/s")
    print(f"   => non-matmul overhead in pipelined decode (C - F): {ms(C - F_)} "
          f"({100 * (C - F_) / C:.0f}% of the step)")


def matmul_block(model, dev, reps=10):
    """Time every Linear of the model on one token, back to back: the weight-streaming floor."""
    lins = [mod for mod in model.modules() if isinstance(mod, torch.nn.Linear)]
    xs = {mod.in_features: torch.randn(1, 1, mod.in_features, device=dev, dtype=model.dtype) for mod in lins}
    sync(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        for mod in lins:
            mod(xs[mod.in_features])
    sync(dev)
    return (time.perf_counter() - t0) / reps


@torch.inference_mode()
def compare(a):
    """A/B in one process: thermal state drifts on a fanless laptop, so alternate the contenders."""
    import statistics
    model, tok, dev = load(dtype=a.dtype)
    prompt = build_prompt(tok, 128, dev)
    N = a.steps
    names = ("cached", *FAST_FLAGS)
    res = {n: [] for n in names}
    res["matmuls only"] = []
    for rnd in range(4):
        for name in names:
            cache, nid = fresh_cache(name, model, prompt, 128 + N + 8)
            step = make_step(name, model, cache)
            for _ in range(4):
                nid = step(nid)
            sync(dev)
            t0 = time.perf_counter()
            for _ in range(N):
                nid = step(nid)
                sync(dev)
                nid.item()
            if rnd:  # round 0 is warmup
                res[name].append((time.perf_counter() - t0) / N)
        t = matmul_block(model, dev)
        if rnd:
            res["matmuls only"].append(t)
    for k, v in res.items():
        med = statistics.median(v)
        print(f"{k:14s} {ms(med)}/token  ({1 / med:.1f} tok/s)   runs: {[round(x * 1e3, 1) for x in v]}")


if __name__ == "__main__":
    main()
