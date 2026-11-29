"""Step 8: long context. How do prompt reading, typing speed and memory grow from 1k to 32k tokens of context?

    uv run python -u tools/long_bench.py
    uv run python -u tools/long_bench.py --lens 1024,4096 --gen 32

Prompts are WikiText-2 (real text), read with chunked prefill (lab/fast.prefill_chunked). Then `--gen` tokens are
decoded with the step-3 "fast" decode step. Also prints what an all-attention model of the same shape would have to
keep (24 attention layers instead of 6 + 18 DeltaNet).
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import J_PER_KWH  # noqa: E402
from lab.fast import FastCache, decode_step, prefill_chunked  # noqa: E402
from lab.generate import sync  # noqa: E402
from lab.model import load  # noqa: E402


def long_text_ids(tok, n):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(t for t in ds["text"] if t.strip()), return_tensors="pt").input_ids
    assert ids.shape[1] >= n, f"only {ids.shape[1]} tokens"
    return ids[:, :n]


@torch.inference_mode()
def run(model, ids, gen, chunk, dev):
    T = ids.shape[1]
    sync(dev)
    t0 = time.perf_counter()
    cache = FastCache.empty(model, T + gen + 1, dev)
    nxt = prefill_chunked(model, ids, cache, chunk=chunk)
    sync(dev)
    ttft = time.perf_counter() - t0
    out = [nxt.item()]
    t1 = time.perf_counter()
    for _ in range(gen - 1):
        nxt = decode_step(model, nxt, cache, compiled=True, metal=True)
        out.append(nxt.item())                                          # syncs, like the other generators
    dec = (gen - 1) / (time.perf_counter() - t1)
    return ttft, dec, cache, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", default="1024,2048,4096,8192,16384,32768")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=256,
                    help="tokens per prefill chunk (1024 hits a Metal 31-buffer limit in inductor-fused kernels)")
    ap.add_argument("--watts", type=float, default=25.0)
    ap.add_argument("--inr-per-kwh", type=float, default=8.0)
    a = ap.parse_args()
    lens = [int(x) for x in a.lens.split(",")]

    model, tok, dev = load(dtype="bf16")
    ids_all = long_text_ids(tok, max(lens)).to(dev)
    cfg = model.config
    n_attn = sum(l.block_type != "linear_attention" for l in model.model.layers)
    kv_per_tok = n_attn * 2 * cfg.num_key_value_heads * cfg.head_dim * 2                 # bf16 bytes
    all_attn_per_tok = len(model.model.layers) * 2 * cfg.num_key_value_heads * cfg.head_dim * 2
    inr = lambda tps: a.watts / tps * 1e6 / J_PER_KWH * a.inr_per_kwh                     # noqa: E731

    print("warmup (compiles the chunk graphs once; all lengths reuse them)...")
    run(model, ids_all[:, :2 * a.chunk], 8, a.chunk, dev)

    print(f"{'context':>8} | {'read prompt':>11} | {'read speed':>11} | {'typing':>9} | {'₹/1M typed':>10} |"
          f" {'₹/1M read':>9} | {'kv cache':>8} | {'deltanet':>8} | {'gpu mem':>7} | all-attention model would keep")
    for L in lens:
        torch.mps.empty_cache()
        ttft, dec, cache, out = run(model, ids_all[:, :L], a.gen, a.chunk, dev)
        nb = cache.nbytes()
        mem = torch.mps.driver_allocated_memory() / 1e9
        print(f"{L:>8} | {ttft:9.2f} s | {L / ttft:7.0f} t/s | {dec:5.1f} t/s | ₹{inr(dec):8.2f} | ₹{inr(L / ttft):7.2f} |"
              f" {nb['kv'] / 1e6:5.0f} MB | {(nb['recurrent'] + nb['conv']) / 1e6:5.0f} MB | {mem:5.2f} GB |"
              f" {all_attn_per_tok * (L + a.gen) / 1e6:5.0f} MB kv")
        if L == lens[-1]:
            print("sample after the longest context:", repr(tok.decode(out[:40])))
    print(f"(kv per token: {kv_per_tok / 1e3:.1f} KB here, {all_attn_per_tok / 1e3:.1f} KB if all "
          f"{len(model.model.layers)} layers were attention)")


if __name__ == "__main__":
    main()
