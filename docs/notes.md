# Detailed notes

The full lab notebook behind the main README: per-step numbers, profiles, and what went wrong along the way.

Take Qwen3.5-2B-Base, run it as naively as possible, then cut its inference cost one optimization at a time.
PyTorch on MPS (Apple M4, 16 GB).

## Model notes (Qwen3.5-2B)
- 24 layers: 18 **Gated DeltaNet** (linear attention, fixed-size recurrent state) + 6 **gated full attention** (every 4th layer, GQA 8q/2kv heads, head_dim 256, partial RoPE 25%).
- Tied 248k-vocab embedding (~0.5B of the params are the embedding / lm_head).
- Has an **MTP head** (multi-token prediction): one extra gated-attention layer that guesses the token after next. HF skips it on load; step 5 loads it straight from the safetensors file as the speculative-decoding guesser.
- We load only the text model (`Qwen3_5ForCausalLM`); the vision tower is skipped.
- No `fla` / `causal-conv1d` CUDA kernels on Mac, so DeltaNet runs on HF's pure-torch fallback.

## Layout
- `lab/model.py` - load the text model
- `lab/engine.py` - **our own forward pass + cache** (from step 1 on, all optimizations go here)
- `lab/fast.py` - step 3 decode path (fused weights, prealloc KV, SDPA, torch.compile'd layer pieces)
- `lab/spec.py` - step 5 speculative decoding: multi-token verify pass with DeltaNet state snapshots/rollback, MTP-head guesser
- `lab/serve.py` - step 6 continuous-batching server: per-slot positions, admit / decode / evict loop (`static=True` = step-4 style)
- `lab/metal_kernels.py` - hand-written Metal kernel for the DeltaNet state update
- `lab/generate.py` - one generate function per step (`naive`, `cached`, `fast_eager`, `fast`, `batch`, `spec`)
- `tools/serve_bench.py` - a burst of mixed-length requests served alone / static / continuous
- `tools/long_bench.py` - step 8: 1k → 32k tokens of WikiText context, chunked prefill, typing speed and memory
- `tools/profile_decode.py` - where does a decode step's time go (`--compare` = A/B in one process)
- `bench.py` - speed / memory / perplexity / $ per 1M tokens → `results.db`
- `verify.py` - greedy output must match HF `generate()`
- `tests/test_engine.py` - tiny random model on CPU, runs in seconds, no download

## Use
```bash
uv run python tests/test_engine.py                 # quick, light
uv run python verify.py --variant cached           # real model, ~1 min
uv run python bench.py --variant naive --dtype fp32   # heavy: do this plugged in
uv run python bench.py --variant cached --dtype fp32
uv run python bench.py --variant fast --dtype bf16 --cooldown 60
uv run python tools/profile_decode.py --compare    # step-3 ablation, one process
uv run python bench.py --variant spec --k 2 --dtype bf16 --gen 512 --no-ppl
uv run python tools/serve_bench.py                 # step 6: 32 mixed requests, 8 slots
uv run python -u tools/long_bench.py               # step 8: long context, ~5 min
uv run python bench.py --show                      # table of all runs
```

## Step 1 - what the cache holds (fp32)
| state | layers | size |
|---|---|---|
| KV cache (full attention) | 6 | 6 × 2 × 2 kv-heads × 256 × 4 B = **24 KB per token**, grows |
| DeltaNet recurrent state | 18 | 18 × 16 heads × 128 × 128 × 4 B = **18.9 MB**, fixed |
| DeltaNet conv state | 18 | 18 × 6144 ch × 3 × 4 B = **1.3 MB**, fixed |

KV only overtakes the fixed DeltaNet state after ~800 tokens - this is why hybrid models are cheap at long context.
Step 1 also computes logits for the last position only (the 248k-vocab lm_head over the whole prompt is pure waste).

## Ladder
| # | step | status |
|---|------|--------|
| 0 | naive: fp32, no cache, recompute whole sequence per token | ✅ 2.43 tok/s · ₹22.85/1M tok · ppl 14.934 |
| 1 | cache: KV for attention layers + recurrent/conv state for DeltaNet layers | ✅ 10.18 tok/s · ₹5.46/1M tok · ppl 14.934 (4.2× cheaper) |
| 2 | fp16 / bf16 (weights + activations; DeltaNet state, softmax, norms stay fp32) | ✅ **bf16**: 19.1 tok/s · ₹2.91/1M tok · ppl 14.945 · 45/64 tokens = fp32 · 4.4 GB - fp16: 17.0 tok/s · ₹3.27 · ppl 14.935 · 64/64 |
| 3 | fewer GPU kernels per token: fused projections, `F.rms_norm`, prealloc KV + SDPA, custom Metal delta-rule kernel, `torch.compile` (lossless) | ✅ **`fast` bf16**: 23.8 tok/s e2e (decode 25.3, vs 19.4 / 20.4 for `cached` in the same session, **+22%**) · ₹2.34/1M tok · ttft 0.203 s · ppl 14.945 · 45/64 = fp32, **64/64 = cached bf16** · 4.3 GB - `fast_eager` (hand-fused only): 22.3 tok/s |
| 4 | static batching: B prompts share every weight read (`--variant batch --batch B`) | ✅ bf16, total tok/s (decode): B=1 19.7 (21.6) · B=2 40.9 (46.1) · B=4 68.1 (85.3) · B=8 103.5 (165.6) · **B=16 109.2 (161.1), ₹0.51/1M tok** (45× cheaper than naive) · 6.05 GB · per-sequence speed drops to 6.8 tok/s at B=16 |
| 4b | fast batched prefill: fused weights, `F.rms_norm`, SDPA (`is_causal`, `enable_gqa`) straight into the prealloc KV, `torch.compile`d chunked DeltaNet | ✅ prefill A/B (same process): B=1 203 → 168 ms, B=16 3.00 → 2.40 s (matmul floor ~2.07 s) · bf16, total tok/s (ttft): B=1 24.6 (0.17 s) · B=4 74.0 (0.61 s) · **B=8 119.8 (1.20 s), ₹0.46/1M tok, 4.38 GB** (50× cheaper than naive) · B=16 109.7 (2.66 s, run got hot: decode fell 161 → 146, which prefill doesn't touch) · ppl 14.939 |
| 5 | speculative decoding with the built-in MTP head as the guesser (`--variant spec --k 2`), 1 user | ✅ bf16, 512-token reply: **41.9 tok/s vs 24.0 for `fast` (+75%), ₹1.33/1M tok** (vs ₹2.32) · 64% of guesses accepted, 2.28 tokens per 2B pass · ttft 0.19 s · 4.33 GB · fp32: **512/512 tokens = `fast`**, `verify.py` 24/24 vs HF |
| 6 | continuous batching: 8 slots, any prompt length, a finished request's slot is refilled right away (`lab/serve.py`) | ✅ 32 mixed requests (prompts 64–256, replies 32–256 tokens), bf16: one at a time 193 s · 21.9 tok/s · ₹2.54/1M · avg wait for first token 93 s → static batches of 8: 57 s · 73.7 tok/s · ₹0.75 · 22 s → **continuous: 42 s · 99.9 tok/s · ₹0.56/1M · avg wait 14 s** (−26% time vs static, 4.6× vs alone) · fp32 tiny-model tests: every request = run alone |
| 7 | prefix caching - lossless | |
| 8 | long context: chunked prefill (`fast.prefill_chunked`, 256-token chunks carrying DeltaNet state + K/V), 1k → 32k tokens; grouped-matmul decode attention for caches ≥ 4k (`fast.decode_attention`) | ✅ bf16, typing speed 25.0 / 23.4 / 23.2 / 22.6 / **21.1 tok/s** at 1k / 4k / 8k / 16k / **32k** (was 17.0 at 32k with SDPA) · reading the prompt 775 → 629 tok/s (32k in 52 s) · attention KV 13 → **403 MB** + DeltaNet **20 MB flat** (an all-attention model of this shape: 1.6 GB) · GPU 4.30 → 5.40 GB · ₹2.22 → ₹2.64 per 1M typed |
| - | ~~weight / KV quantization, pruning, distillation~~ - skipped: they trade quality for cost | |

Step 4 notes:
- **Lossless in fp32**: on the real model, a batch of 16 gives every row the same 32 greedy tokens as running it alone (and the tiny-model tests check this on CPU + MPS).
- **In bf16, rows can drift** from their single run (`=b1` column: first mismatch). Different batch sizes make MPS pick different matmul kernels, which add in a different order, and bf16 only has ~3 digits.
  Example: row 7 of the B=16 batch, first token: alone the top two logits were 17.625 vs 17.5 (one bf16 step apart at that size);
  in the batch they swapped. Near-ties flip; the math is the same.
- **Decode stops scaling at B≈8** (165 → 161 tok/s at 16): the GPU is no longer just reading weights, it's doing real compute.
- **Prefill is now the bottleneck**: TTFT grows ~linearly (0.24 s → 3.1 s at B=16) because the prompt still goes through the
  step-1 `engine.forward` (HF's chunked DeltaNet). That's why end-to-end trails decode so much at large B.
- Prompts in a batch must have equal length (no padding yet); bench takes different 128-token slices of the passage.

Step 4b notes (prefill profile, B=16, T=128, bf16, before → floor):
- MLP 1414 ms vs 1364 ms matmul floor: MPS matmuls top out at **~2.7 TFLOPS** (bf16 = fp16; fp32 2.4), so big-batch prefill is compute-bound.
- HF's chunked delta rule: ~4 ms/layer of real math (`solve_triangular` + matmuls) + ~17 ms of elementwise passes; `torch.compile` → 9 ms/layer.
- Norms 165 ms, attention 194 ms (repeat_interleave + manual softmax), DeltaNet glue: replaced by the step-3 tricks.
- ppl 14.945 → 14.939: same math, different bf16 rounding points (SDPA vs hand-written softmax, fused norms). fp32 `verify.py --variant fast` still 24/24 vs HF.
- `fast.prefill_engine` keeps the old path for A/B.

Step 5 notes:
- **How it works**: the MTP head guesses k tokens (cheap), the 2B checks `[pending, guess1..k]` in ONE pass
  (k+1 rows share one weight read: verify T=1/2/3/4 = 38.8/44.4/44.7/45.8 ms), we keep guesses up to the first miss
  plus the 2B's own token there. Greedy, so every emitted token is the 2B's pick.
- **Rollback is the Qwen3.5-specific part**: attention K/V past `seen` just get overwritten, but a DeltaNet state can't
  "un-see" a wrong guess. The verify pass runs the delta rule token by token into a snapshot buffer (state after each
  token, ~1 MB/layer each), then copies back the one for the last kept token. Conv state: slice the kept input window.
- **MTP wiring** (as in vLLM's qwen3_next_mtp): `fc([norm(embed(tok_t+1)) | norm(h_t)])` → one gated-attention layer
  (own KV cache) → norm → lm_head; h_t is the 2B's *final-normed* hidden (teacher-forced: 62.8% right vs 57.5% pre-norm).
  Further guesses chain on the MTP's own output.
- **Cheap guesses**: the 1 GB lm_head made one guess cost 11 ms. Guesses score only the first 32k vocab rows
  (`--draft-vocab`, common tokens have low ids: 62/64 of the 2B's picks are below 32k) → 4.2 ms. Still lossless: a token
  outside 32k just can't be guessed, the 2B still decides.
- **bf16 drift**: the bf16 output matches `fast` for the first 70 of 512 tokens, then a near-tie flips (the k+1-row matmuls
  use different kernels than 1-row ones, same effect as batching), and the texts go separate ways. fp32: 512/512 identical.
- **k=3 looked faster (58.8 tok/s) but don't trust it**: after drifting, its text fell into a "B. B. B. …" loop, which is
  trivially guessable (76% accepted). k=2's text stayed normal. Short 64-token runs: k=2 37.0, k=3 37.9 decode tok/s.
- **Not for big batches**: speculation spends the GPU's idle time while it waits on memory; batching already uses that
  time for other users. It's a single-user latency win; for bulk cost, batching (₹0.46) still wins.
- Skipped the 0.8B draft model: a guess would read ~1.6 GB (~17 ms vs the MTP's 4 ms); even at 80% accepted that's ~30 tok/s.
- Numbers are one prompt, on battery; expect ±10% across prompts.

Step 6 notes:
- **Per-slot positions** are the only change to the decode math: RoPE angle, K/V write index and attention mask come from
  each row's own length. DeltaNet needs nothing: every slot already has its own fixed-size state.
- **Admit** = prefill the new prompt alone (batch 1, compiled), copy its K/V + DeltaNet state + conv window into the free
  slot. Everyone else waits out that one prefill (~0.1–0.3 s); chunked prefill would hide it.
- **Why continuous beats static**: static batches wait for their longest reply (929 decode steps for the burst, many rows
  idle), continuous refills slots as soon as they free up (660 steps). Same per-step cost, fewer steps.
- **Per-user speed drops** (23 → 16 tok/s) because each step now serves 8 people; total throughput and the wait in line
  are what improve. A server trades a little per-user speed for a lot of capacity.
- **bf16: 12/32 replies identical to running alone** (the rest drift after a near-tie, same cause as steps 4 and 5:
  batch-8 matmuls use different kernels than batch-1). The tiny-model fp32 tests (CPU + MPS, compiled + Metal) check
  every request matches exactly, static and continuous, with requests joining and leaving mid-flight.
- Prompt lengths come from 4 sizes because each distinct length compiles its own prefill graph (`dynamic=False`).
- Bug caught by the real run: state buffers made inside `inference_mode` can't be updated outside it; `step`/`_admit` now
  run under `inference_mode` (the tests had missed it because the whole test runs inside it).

Step 8 notes (1 user, bf16, 64 tokens typed after each context):

| context | read prompt | typing (SDPA → grouped) | KV cache | DeltaNet | all-attention model's KV |
|---|---|---|---|---|---|
| 1k | 1.3 s | 25.0 → 25.0 tok/s | 13 MB | 20 MB | 53 MB |
| 4k | 5.2 s | 24.2 → 23.4* | 51 MB | 20 MB | 204 MB |
| 8k | 10.7 s | 23.4 → 23.2 | 101 MB | 20 MB | 406 MB |
| 16k | 22.9 s | 20.2 → 22.6 | 202 MB | 20 MB | 808 MB |
| 32k | 52.1 s | 17.0 → **21.1** | 403 MB | 20 MB | 1,614 MB |

\* within run-to-run noise; one full run showed 19.3 at 4k, two repeats gave 23.4 / 23.3.

- **Why it holds up**: only 6 of 24 layers look back over the context (12.3 KB/token vs 49.2 KB if all 24 were attention).
  The 18 DeltaNet layers carry a fixed 20 MB summary, so their cost per token never grows.
- **Typing at 32k: 40 → 59 ms/token with SDPA, 47 ms after the fix.** Reading the extra 403 MB of KV should cost ~4 ms;
  SDPA's MPS decode path took 2.68 ms/layer at 32k (vs a 0.67 ms read floor). `decode_attention` does one matmul per
  kv head with its 4 query heads as rows, so each key is read once: 0.87 ms/layer. Same math as HF's eager attention
  (scores in bf16 × scale, softmax fp32); fp32 tests: same tokens as SDPA. In bf16 the long-context text can differ after
  a while (near-tie rounding: the 32k sample now says "blow it to pieces" where SDPA's said "blow it up").
  Used only for caches ≥ 4k tokens: at 1k SDPA is slightly faster (0.16 vs 0.19 ms).
- **Reading slows slightly** (774 → 612 tok/s): each 256-token chunk's attention looks further back; the matmuls dominate.
- **Chunks of 256**, not 1024: compiling the 1024-token DeltaNet chunk makes inductor fuse a Metal kernel with more than
  31 buffer arguments, which Metal rejects. Tests: chunked prefill = one-shot prefill (CPU + MPS, chunks 8/16/45).
- The model stays coherent: after 32k tokens of WikiText it continues the article it's in.

(Numbers on AC power, MacBook Air M4 - fanless, so expect ±5% run-to-run drift from heat. Battery runs were within 2%.)

## Step 3 - what the profile said (`tools/profile_decode.py`, bf16, after a 128-token prompt)
Step 2 (`cached`) decode: **52 ms/token**. Broken down:
- **Not Python-bound.** The CPU enqueues a whole token in ~7 ms; the GPU needs ~52. Synced-every-token and
  pipelined (one sync per 48 tokens) runs were the same speed, so dropping the per-token `.item()` buys nothing.
  `fast` still syncs every token, which keeps bench's per-token timings honest.
- **Matmuls: ~38 ms.** All 187 projections back to back stream 3.76 GB at ~99 GB/s. A plain `W.sum()` or a
  hand-written Metal GEMV also tops out at ~100–105 GB/s, so this is the practical floor: **~27 tok/s, not the 32
  from 120 GB/s on paper.** The 248k-vocab lm_head alone is 1 GB = ~10 ms/token.
- **Everything else: ~14 ms**, from ~2,500 dispatched aten ops per token (`fast_eager` is down to ~1,050 non-view ops): casts (348 `to`), muls, adds,
  norm pieces. Each Metal kernel costs ~5 µs of GPU time even on a 2048-element vector. The DeltaNet decode step
  also wrote broadcast-multiply-then-sum over the 1 MB fp32 state, so each of 18 layers made ~6 full passes over it (~140 µs/layer).

What each fix bought (ms/token, interleaved in one process with `--compare` because heat drift between runs is ±5%):

| variant | ms/token | what changed |
|---|---|---|
| `cached` (step 2) | 52.0 | - |
| `fast_eager` | 44.5 | fused qkv/z/b/a, gate/up, q/k/v matmuls (weights shared as views, no extra memory) · `F.rms_norm` + precomputed `(1+w).float()` (1 kernel instead of ~8) · delta rule as `bmm`/`baddbmm_` in place · prealloc KV + `scaled_dot_product_attention(enable_gqa=True)` · RoPE table computed once |
| + Metal kernel | 41.8 | `lab/metal_kernels.py`: one kernel reads the state once, decays, recalls, updates, reads with q, and writes it once (~140 → ~15 µs/layer) |
| + `torch.compile` only | 43.3 | inductor's Metal backend fuses the remaining elementwise chains. Works on MPS in torch 2.15, with `emulate_precision_casts` so bf16 rounding matches eager |
| **`fast`** (both) | **40.3** | 94% of the way to matmul-only time (37.2). What's left: SDPA, KV writes, conv, graph boundaries |

Not done / didn't help: removing host syncs (GPU-bound, see above), a custom GEMV (no faster than PyTorch's, ~100 GB/s),
compiling the whole step (the growing KV length would recompile every token, so attention stays eager).
Gotcha: fusing weights on the GPU left `current_allocated_memory` flat but grew the Metal driver footprint
from 4.3 to 6.5 GB (rows 9–10 in results.db). Freed blocks sit in heaps shared with live weights. Fix: fuse on the CPU, then move the model back.
Prefill (TTFT) and perplexity still use the step-1/2 `engine.forward`, so they didn't change. `verify.py --variant fast` (fp32) passes 24/24,
and bf16 `fast` produces the same 64 tokens as bf16 `cached`.

Rule: every step runs `verify.py` (exact match for lossless steps) and `bench.py` (perplexity for lossy ones).
