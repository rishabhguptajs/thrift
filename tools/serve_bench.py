"""Step 6 benchmark: a burst of mixed requests (different prompt AND reply lengths), served three ways:
    alone       one request at a time through "fast" (no batching)
    static      step-4-style batches: S requests start together, the next S wait for the slowest one
    continuous  S slots, a finished request's slot is refilled right away

    uv run python tools/serve_bench.py                     # 32 requests, 8 slots
    uv run python tools/serve_bench.py --n 48 --slots 16

Prompt lengths come from a few sizes (64/128/192/256) because each distinct length compiles its own prefill
graph; reply lengths are any value in [--min-gen, --max-gen]. All requests arrive at t=0 (a queue that's
already full), so the numbers are "how fast does the server drain a busy queue".
"""
import argparse
import random
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import PROMPT_FILE, J_PER_KWH  # noqa: E402
from lab.generate import generate_fast, sync  # noqa: E402
from lab.model import load  # noqa: E402
from lab.serve import Request, Server  # noqa: E402


def make_requests(tok, n, lens, min_gen, max_gen, seed, device):
    ids = tok(PROMPT_FILE.read_text(), return_tensors="pt").input_ids[0]
    rng = random.Random(seed)
    out = []
    for i in range(n):
        T = rng.choice(lens)
        start = rng.randrange(0, len(ids) - T)
        out.append((ids[start:start + T].to(device), rng.randint(min_gen, max_gen)))
    return out


def run_alone(model, reqs):
    t0 = time.perf_counter()
    res = []
    for p, n in reqs:
        start = time.perf_counter()                       # it waited in line until now
        toks, tim = generate_fast(model, p[None], n)
        res.append((toks, start + tim[0] - t0, time.perf_counter() - t0))
    return res, time.perf_counter() - t0


def run_server(model, reqs, slots, static, max_len):
    srv = Server(model, slots=slots, max_len=max_len, static=static)
    for i, (p, n) in enumerate(reqs):
        srv.submit(Request(prompt=p, max_new=n, rid=i))
    t0 = time.perf_counter()
    done = srv.run()
    wall = time.perf_counter() - t0
    return [(r.tokens, r.t_first - t0, r.t_done - t0) for r in done], wall, srv.steps


def report(name, res, wall, ref, watts, inr_per_kwh, steps=None):
    total = sum(len(t) for t, _, _ in res)
    tps = total / wall
    ttft = [f for _, f, _ in res]
    per_user = [(len(t) - 1) / (d - f) for t, f, d in res if len(t) > 1 and d > f]
    lead = [next((i for i, (a, b) in enumerate(zip(t, r)) if a != b), len(r)) for (t, _, _), (r, _, _) in zip(res, ref)]
    same = sum(l == len(r) for l, (r, _, _) in zip(lead, ref))
    inr = watts / tps * 1e6 / J_PER_KWH * inr_per_kwh
    q = sorted(ttft)
    print(f"{name:11s} | {wall:6.1f} s | {tps:6.1f} tok/s | ₹{inr:4.2f}/1M | first token: avg {statistics.mean(ttft):5.1f} s,"
          f" p90 {q[int(0.9 * (len(q) - 1))]:5.1f} s | per-user speed {statistics.mean(per_user):5.1f} tok/s |"
          f" identical to alone {same}/{len(res)}" + (f" | {steps} decode steps" if steps else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--lens", default="64,128,192,256")
    ap.add_argument("--min-gen", type=int, default=32)
    ap.add_argument("--max-gen", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--watts", type=float, default=25.0)
    ap.add_argument("--inr-per-kwh", type=float, default=8.0)
    a = ap.parse_args()

    model, tok, dev = load(dtype=a.dtype)
    lens = [int(x) for x in a.lens.split(",")]
    reqs = make_requests(tok, a.n, lens, a.min_gen, a.max_gen, a.seed, dev)
    max_len = max(lens) + a.max_gen + 1
    print(f"{a.n} requests, prompts {sorted(set(lens))}, replies {a.min_gen}-{a.max_gen} tokens "
          f"(total {sum(n for _, n in reqs)} to generate), {a.slots} slots, {a.dtype}")

    print("warmup (compiles one prefill graph per prompt length + the slot decode step)...")
    warm = [(p, 4) for p in {len(p): p for p, _ in reqs}.values()]
    run_server(model, warm * 2, a.slots, False, max_len)
    for p, _ in warm:
        generate_fast(model, p[None], 4)
    sync(dev)

    ref, wall = run_alone(model, reqs)
    report("alone", ref, wall, ref, a.watts, a.inr_per_kwh)
    for static in (True, False):
        res, wall, steps = run_server(model, reqs, a.slots, static, max_len)
        report("static" if static else "continuous", res, wall, ref, a.watts, a.inr_per_kwh, steps)


if __name__ == "__main__":
    main()
