# thrift

How cheap can you make a language model *without making it dumber*?

thrift takes **Qwen3.5-2B-Base**, runs it on a **MacBook Air M4 (16 GB)** in plain PyTorch, and cuts the cost per token
one step at a time. Every step is **lossless**: no quantization, no pruning, no distillation. Each one is checked
against Hugging Face's own implementation and against the step before it.

**₹22.85 → ₹0.46 per million tokens (~50× cheaper), and 2.4 → 41.9 tokens/sec for a single user.**

![cost per 1M tokens, step by step](assets/cost-ladder.png)

## Results

All numbers are bf16 on the M4 GPU unless noted. Cost assumes 25 W at ₹8 per kWh (`bench.py --watts`, `--inr-per-kwh`).
Raw runs are in [`results.db`](results.db) (`uv run python bench.py --show`).

| # | Step | Speed | ₹ / 1M tokens | Quality check |
|---|---|---|---|---|
| 0 | Naive: fp32, recompute the whole sequence for every token | 2.4 tok/s | ₹22.85 | perplexity 14.934 |
| 1 | Cache: KV for the attention layers, recurrent + conv state for DeltaNet | 10.2 tok/s | ₹5.46 | identical tokens, ppl 14.934 |
| 2 | bf16 weights and activations (state, softmax, norms stay fp32) | 19.1 tok/s | ₹2.91 | ppl 14.945 |
| 3 | Fewer GPU kernels: fused projections, prealloc KV + SDPA, a custom Metal kernel, `torch.compile` | 23.8 tok/s | ₹2.34 | identical to step 2 |
| 4 | Static batching (8 prompts share each weight read) + fast batched prefill | 119.8 tok/s total | **₹0.46** | fp32: every row = run alone |
| 5 | Speculative decoding with the model's own MTP head, 1 user, 512-token reply | **41.9 tok/s** | ₹1.33 | fp32: 512/512 tokens identical |
| 6 | Continuous batching: 32 mixed requests, 8 slots | 99.9 tok/s total | ₹0.56 | fp32: every request = run alone |
| 8 | Long context: 32k-token prompt, chunked prefill + grouped decode attention | 21.1 tok/s at 32k | ₹2.64 | coherent after 32k tokens |

### Serving many users (step 6)

32 requests arrive at once, prompts 64 to 256 tokens, replies 32 to 256 tokens.

| | All 32 done | Total speed | ₹ / 1M | Avg wait for first token |
|---|---|---|---|---|
| One at a time | 193 s | 21.9 tok/s | ₹2.54 | 93 s |
| Static batches of 8 | 57 s | 73.7 tok/s | ₹0.75 | 22 s |
| **Continuous batching** | **42 s** | **99.9 tok/s** | **₹0.56** | **14 s** |

![continuous batching](assets/continuous-batching.png)

### Long context (step 8)

| Context | Read prompt | Typing speed | Attention KV | DeltaNet state | An all-attention model would keep |
|---|---|---|---|---|---|
| 1k | 1.3 s | 25.0 tok/s | 13 MB | 20 MB | 53 MB |
| 8k | 10.7 s | 23.2 tok/s | 101 MB | 20 MB | 406 MB |
| 32k | 52.1 s | 21.1 tok/s | 403 MB | 20 MB | 1.6 GB |

## What I learned

**1. Generating text is a memory problem, not a math problem.**
Every token, the GPU has to read all 3.76 GB of weights. At ~100 GB/s that alone takes ~37 ms, so one user can never go
faster than ~27 tok/s. Almost every trick below is a way to get more out of each read.

**2. The cache is the first and biggest win.** Without it, every new token re-reads the whole conversation. Qwen3.5 is a
hybrid: 18 of its 24 layers are Gated DeltaNet, which keeps one fixed-size memory (~20 MB) instead of a growing history.
Only the 6 attention layers grow with the text.

**3. Small kernels add up.** After bf16, a token took 52 ms but only 38 ms of that was matmuls. The rest was ~2,500 tiny
GPU jobs (casts, norms, adds) at ~5 µs each. Fusing weights, using fused norms, and one hand-written Metal kernel for
the DeltaNet update got it to 40 ms, 94% of the way to the matmul-only floor.

**4. Python was never the bottleneck.** The CPU queued a whole token in 7 ms while the GPU took 40. Rewriting the loop
in C++ would not have helped. Profile first.

**5. Batching is where cheap API prices come from.** 8 users share one weight read, so 8 tokens cost about as much as 1.
Speed per user drops a little, cost per token drops ~5×. Continuous batching (refill a slot the moment a reply ends) beat
fixed batches by 26%, because nobody waits on the slowest request.

**6. Speculative decoding helps one user, not a busy server.** A cheap guesser proposes tokens and the big model checks
several at once, which costs about the same as writing one. It uses idle GPU time, so it shines for a single chat (+75%)
and fades when batching already fills the GPU. The hard part on this model was undoing wrong guesses: DeltaNet memory
can't "un-see" a token, so the verify pass snapshots the state after every token and rolls back.

**7. "Lossless" has fine print in bf16.** Batching, speculation and different attention code all add numbers in a
different order. bf16 only keeps ~3 significant digits, so when two candidate tokens are nearly tied, the winner can flip
and the text goes a different (equally valid) way. In fp32 every step gives the exact same tokens. That's the real test.

**8. The library default isn't always fast.** PyTorch's attention on Mac took 2.68 ms per layer at 32k context, 4×
slower than just reading the data. One matmul per key head (instead of per query head) brought it to 0.87 ms. Measure
before writing custom kernels: this fix was ten lines of PyTorch.

**9. Cost depends on how busy you are.** The model is cheap; idle hardware isn't. The same GPU costs 3 to 10× more per
token at 30% load than at full load. That's why small-model APIs are a volume game.

## Run it

Needs an Apple Silicon Mac and [uv](https://docs.astral.sh/uv/). The model (~4 GB) downloads on first use.

```bash
uv sync
uv run python tests/test_engine.py                       # tiny random model, CPU + GPU checks, ~20 s
uv run python verify.py --variant fast --dtype fp32      # real model vs HF generate()
uv run python bench.py --variant fast --dtype bf16       # speed, memory, perplexity, cost
uv run python bench.py --variant spec --dtype bf16 --gen 512 --no-ppl
uv run python bench.py --variant batch --batch 8 --dtype bf16
uv run python tools/serve_bench.py                       # continuous batching, 32 mixed requests
uv run python -u tools/long_bench.py                     # 1k to 32k context
uv run python bench.py --show                            # every recorded run
```

Heavy runs (real model) take a few minutes each. Plug the laptop in: it's fanless, so expect ±5% from heat.

## Layout

| File | What it is |
|---|---|
| `lab/model.py` | loads the text model |
| `lab/engine.py` | step 1: our own forward pass and cache, written to mirror HF |
| `lab/fast.py` | steps 3, 4b, 8: fused weights, compiled layer pieces, prefill (one-shot and chunked), decode |
| `lab/metal_kernels.py` | hand-written Metal kernel for the DeltaNet state update |
| `lab/spec.py` | step 5: multi-token verify with state rollback, MTP-head guesser |
| `lab/serve.py` | step 6: continuous-batching server with per-slot positions |
| `lab/generate.py` | one generator per step (`naive`, `cached`, `fast`, `batch`, `spec`, ...) |
| `bench.py`, `verify.py`, `lab/metrics.py` | speed / memory / perplexity / cost, and exact-match checks |
| `tools/` | decode profiler, serving benchmark, long-context benchmark |
| `tests/test_engine.py` | tiny random model: every step checked for exact output |
| [`docs/notes.md`](docs/notes.md) | the full lab notebook: profiles, per-step numbers, dead ends |

## Not done (yet)

- Prefix caching (reuse the memory of a shared system prompt)
- Chunked prefill inside the server, so a new user joining doesn't pause everyone
- A single-file C + Metal version, for learning

Quantization, pruning and distillation are left out on purpose: they trade quality for cost.

## License

MIT
