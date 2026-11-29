"""Generation loops. Each optimization step adds a new function here so they can be compared.

Every generator returns (new_token_ids, timings) where timings is a list of per-token seconds.
timings[0] is time-to-first-token (includes processing the prompt).
"""
import time

import torch


def sync(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def generate_naive(model, input_ids: torch.Tensor, max_new_tokens: int):
    """Step 0: no cache at all. Every new token re-runs the model over the WHOLE sequence.

    Cost per token grows with sequence length, so total cost is ~quadratic in output length
    (worse for the 6 full-attention layers, which are quadratic per forward on top of that).
    """
    device = input_ids.device
    ids = input_ids
    new_tokens, timings = [], []
    for _ in range(max_new_tokens):
        t0 = time.perf_counter()
        logits = model(input_ids=ids, use_cache=False).logits  # [1, seq, vocab]
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # greedy
        sync(device)
        timings.append(time.perf_counter() - t0)
        ids = torch.cat([ids, next_id], dim=1)
        new_tokens.append(next_id.item())
    return new_tokens, timings


@torch.inference_mode()
def generate_cached(model, input_ids: torch.Tensor, max_new_tokens: int):
    """Step 1: our own forward pass with a cache (see lab/engine.py).

    - prefill: run the whole prompt once, filling the KV cache (attention layers) and the
      conv + recurrent state (DeltaNet layers). This is time-to-first-token.
    - decode: feed ONLY the newest token; every layer reads what it needs from the cache.
      Per-token cost is now ~constant instead of growing with the sequence.
    - logits are computed for the last position only.
    """
    from lab.engine import Cache, forward

    device = input_ids.device
    cache = Cache.empty(len(model.model.layers))
    new_tokens, timings = [], []

    t0 = time.perf_counter()
    logits = forward(model, input_ids, cache)  # prefill
    next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    sync(device)
    timings.append(time.perf_counter() - t0)
    new_tokens.append(next_id.item())

    for _ in range(max_new_tokens - 1):
        t0 = time.perf_counter()
        logits = forward(model, next_id, cache)  # decode: one token in, one token out
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        sync(device)
        timings.append(time.perf_counter() - t0)
        new_tokens.append(next_id.item())

    generate_cached.last_cache = cache  # so callers can inspect cache.nbytes()
    return new_tokens, timings


@torch.inference_mode()
def generate_fast(model, input_ids: torch.Tensor, max_new_tokens: int,
                  compiled: bool = True, metal: bool = True):
    """Step 3: same math as "cached", fewer GPU kernels per decode step (see lab/fast.py).

    "fast":       hand-fused eager code + torch.compile of the fixed-shape pieces + a custom Metal
                  kernel for the DeltaNet state update (on MPS).
    "fast_eager": only the hand-fused eager code (compiled=False, metal=False), kept as an ablation.

    The loop is deliberately identical to generate_cached: we still sync + .item() every token.
    The profile showed decode is GPU-bound (CPU enqueues a token in ~7 ms, GPU takes ~52 ms), so
    letting the CPU run ahead would not make tokens arrive faster, and per-token timings stay honest.
    """
    from lab.fast import FastCache, decode_step, prefill

    device = input_ids.device
    new_tokens, timings = [], []

    t0 = time.perf_counter()
    # the cache is part of the work: preallocating KV for prompt + all new tokens counts toward TTFT
    cache = FastCache.empty(model, input_ids.shape[1] + max_new_tokens, device, batch=input_ids.shape[0])
    next_id = prefill(model, input_ids, cache, compiled=compiled)
    sync(device)
    timings.append(time.perf_counter() - t0)
    new_tokens.append(next_id.item())

    for _ in range(max_new_tokens - 1):
        t0 = time.perf_counter()
        next_id = decode_step(model, next_id, cache, compiled=compiled, metal=metal)
        sync(device)
        timings.append(time.perf_counter() - t0)
        new_tokens.append(next_id.item())

    generate_fast.last_cache = cache
    return new_tokens, timings


def generate_fast_eager(model, input_ids: torch.Tensor, max_new_tokens: int):
    out = generate_fast(model, input_ids, max_new_tokens, compiled=False, metal=False)
    generate_fast_eager.last_cache = generate_fast.last_cache
    return out


@torch.inference_mode()
def generate_batch(model, input_ids: torch.Tensor, max_new_tokens: int,
                   compiled: bool = True, metal: bool = True):
    """Step 4: static batching. B prompts (same length) go through the "fast" path TOGETHER.

    Why it's cheaper: decode is memory-bound, i.e. a step's cost is mostly reading 3.76 GB of weights.
    With B sequences in the batch, every weight that's read gets used B times (a [B, in] x [in, out]
    matmul instead of B separate [1, in] ones), so one weight read yields B tokens.
    Each sequence keeps its own KV cache rows and its own DeltaNet state; nothing is shared between
    them except the weights, so each row computes the same thing it would alone.

    input_ids: [B, T]. Returns (tokens, timings): tokens is a list of B lists of token ids,
    timings[i] is the wall time of step i, which produced B tokens.
    """
    from lab.fast import FastCache, decode_step, prefill

    device = input_ids.device
    B = input_ids.shape[0]
    steps, timings = [], []

    t0 = time.perf_counter()
    cache = FastCache.empty(model, input_ids.shape[1] + max_new_tokens, device, batch=B)
    next_id = prefill(model, input_ids, cache, compiled=compiled)  # [B, 1]
    sync(device)
    timings.append(time.perf_counter() - t0)
    steps.append(next_id[:, 0].tolist())

    for _ in range(max_new_tokens - 1):
        t0 = time.perf_counter()
        next_id = decode_step(model, next_id, cache, compiled=compiled, metal=metal)
        sync(device)                                              # same per-step sync as "fast"
        timings.append(time.perf_counter() - t0)
        steps.append(next_id[:, 0].tolist())

    generate_batch.last_cache = cache
    return [list(row) for row in zip(*steps)], timings


def generate_batch_eager(model, input_ids: torch.Tensor, max_new_tokens: int):
    return generate_batch(model, input_ids, max_new_tokens, compiled=False, metal=False)


def generate_spec(model, input_ids: torch.Tensor, max_new_tokens: int, k: int = 2, draft_vocab: int | None = 32768,
                  **kw):
    """Step 5: speculative decoding with the checkpoint's MTP head as the guesser (see lab/spec.py).
    Greedy and lossless: every emitted token is the 2B's own pick. Batch 1."""
    from lab import spec
    out = spec.generate_spec(model, input_ids, max_new_tokens, k=k, draft_vocab=draft_vocab, **kw)
    generate_spec.last_cache, generate_spec.last_stats = spec.generate_spec.last_cache, spec.generate_spec.last_stats
    return out


GENERATORS = {
    "naive": generate_naive,
    "cached": generate_cached,
    "fast_eager": generate_fast_eager,
    "fast": generate_fast,
    "batch": generate_batch,           # takes [B, T] prompts, returns B token lists (see bench --batch)
    "spec": generate_spec,             # MTP-head speculative decoding (bench --k, --draft-vocab)
}
