"""Benchmark one (generator, dtype) configuration and log it to results.db.

Examples:
    uv run python bench.py --variant naive --dtype fp32
    uv run python bench.py --variant naive --dtype fp32 --gen 128 --no-ppl
    uv run python bench.py --show          # print all logged runs

Cost model = electricity only (headline):
    J/token          = watts / tokens_per_sec
    ₹ per 1M tokens  = J/token * 1e6 / 3.6e6 (J per kWh) * inr_per_kwh
--watts defaults to an ASSUMED 25 W. Get a real figure by running this in another terminal during a benchmark
and passing the average "Combined Power" (mW -> W) as --watts:
    sudo powermetrics --samplers cpu_power,gpu_power -i 1000 | grep -E "Combined Power"
"""
import argparse
import datetime as dt
import functools
import json
import sqlite3
import statistics
import time
from pathlib import Path

import torch

from lab.generate import GENERATORS, sync
from lab.metrics import memory_gb, perplexity, reset_peak_memory
from lab.model import MODEL_ID, load, param_count

DB = Path(__file__).parent / "results.db"
PROMPT_FILE = Path(__file__).parent / "prompts" / "passage.txt"

SCHEMA = """
create table if not exists runs (
  id integer primary key, ts text, model text, variant text, dtype text, device text,
  prompt_len int, gen_len int, runs int,
  ttft_s real, decode_tok_s real, e2e_tok_s real, mem_gb real, ppl real,
  usd_per_1m real, j_per_tok real, sample text, notes text, inr_per_1m real, watts real,
  tokens text, match_fp32 int, batch int, match_b1 int
)"""

J_PER_KWH = 3.6e6


def inr_per_1m(j_per_tok: float, inr_per_kwh: float) -> float:
    return j_per_tok * 1e6 / J_PER_KWH * inr_per_kwh


def connect(inr_per_kwh: float = 8.0) -> sqlite3.Connection:
    """Open the DB, adding the electricity-cost columns to older databases and backfilling them."""
    con = sqlite3.connect(DB)
    con.execute(SCHEMA)
    cols = {r[1] for r in con.execute("pragma table_info(runs)")}
    for col, typ in (("inr_per_1m", "real"), ("watts", "real"), ("tokens", "text"), ("match_fp32", "int"),
                     ("batch", "int"), ("match_b1", "int")):
        if col not in cols:
            con.execute(f"alter table runs add column {col} {typ}")
    con.execute("update runs set watts = 25.0 where watts is null")
    con.execute("update runs set batch = 1 where batch is null")
    con.execute("update runs set inr_per_1m = j_per_tok * 1e6 / ? * ? where inr_per_1m is null",
                (J_PER_KWH, inr_per_kwh))
    con.commit()
    return con


def build_prompt(tok, prompt_len: int, device, batch: int = 1) -> torch.Tensor:
    """[batch, prompt_len] prompts. Row 0 is always the passage's first prompt_len tokens (so batch runs
    stay comparable with the fp32 reference); row i starts i*stride tokens later, so rows differ."""
    ids = tok(PROMPT_FILE.read_text(), return_tensors="pt").input_ids
    assert ids.shape[1] >= prompt_len, f"passage only has {ids.shape[1]} tokens"
    stride = (ids.shape[1] - prompt_len) // max(batch - 1, 1) if batch > 1 else 0
    return torch.cat([ids[:, i * stride:i * stride + prompt_len] for i in range(batch)]).to(device)


def show():
    con = connect()
    rows = con.execute(
        "select id, variant, dtype, batch, prompt_len, gen_len, round(ttft_s,3), round(decode_tok_s,2),"
        " round(e2e_tok_s,2), round(mem_gb,2), round(ppl,3), round(inr_per_1m,2), round(j_per_tok,2),"
        " watts, match_fp32, match_b1, notes from runs order by id"
    ).fetchall()
    hdr = ["id", "variant", "dtype", "batch", "prompt", "gen", "ttft_s", "decode_tok/s", "e2e_tok/s",
           "mem_gb", "ppl", "₹/1M tok", "J/tok", "watts", "=fp32", "=b1", "notes"]
    widths = [max(len(str(x)) for x in col) for col in zip(hdr, *rows)] if rows else [len(h) for h in hdr]
    for r in [hdr, *rows]:
        print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="naive", choices=list(GENERATORS))
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--device", default=None)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--batch", type=int, default=1, help="sequences generated together (variant 'batch' only)")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--k", type=int, default=2, help="guesses per verify pass (variant 'spec' only)")
    ap.add_argument("--draft-vocab", type=int, default=32768,
                    help="MTP guesses score only the first N vocab rows; 0 = full vocab (variant 'spec' only)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--no-ppl", action="store_true")
    ap.add_argument("--ppl-tokens", type=int, default=4096)
    ap.add_argument("--inr-per-kwh", type=float, default=8.0, help="electricity price, ₹ per unit")
    ap.add_argument("--watts", type=float, default=25.0,
                    help="package power under load (assumed unless measured with powermetrics)")
    ap.add_argument("--cooldown", type=float, default=0,
                    help="seconds to idle before timed runs (fanless Macs throttle when hot)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    if a.show:
        return show()

    t = time.perf_counter()
    model, tok, dev = load(a.model, a.dtype, a.device)
    print(f"loaded {a.model} ({param_count(model)/1e9:.2f}B params, {a.dtype}) on {dev} "
          f"in {time.perf_counter()-t:.1f}s")

    gen = GENERATORS[a.variant]
    if a.variant == "spec":
        gen = functools.partial(gen, k=a.k, draft_vocab=a.draft_vocab or None)
    is_batch = a.variant == "batch"
    assert is_batch or a.batch == 1, "--batch > 1 needs --variant batch"
    B = a.batch
    prompt = build_prompt(tok, a.prompt_len, dev, B) if is_batch else build_prompt(tok, a.prompt_len, dev)

    print("warmup...")
    gen(model, prompt, a.gen)  # full-length warmup: a short one left run 1 visibly slower
    sync(dev)
    reset_peak_memory(dev)
    if a.cooldown:
        print(f"cooling down {a.cooldown:.0f}s...")
        time.sleep(a.cooldown)

    ttfts, decodes, e2es = [], [], []
    for r in range(a.runs):
        out, timings = gen(model, prompt, a.gen)
        ttft, rest = timings[0], timings[1:]
        # every step yields B tokens (one per sequence): these are TOTAL tokens/s across the batch
        decode = B * len(rest) / sum(rest)
        e2e = B * len(timings) / sum(timings)
        ttfts.append(ttft); decodes.append(decode); e2es.append(e2e)
        per_seq = f"  ({e2e / B:.2f} tok/s per sequence)" if is_batch else ""
        if a.variant == "spec":
            st = GENERATORS["spec"].last_stats
            per_seq = f"  (guesses accepted {st['accept_rate']:.0%}, {st['tokens_per_round']:.2f} tokens per 2B pass)"
        print(f"run {r+1}: ttft {ttft:.3f}s  decode {decode:.2f} tok/s  e2e {e2e:.2f} tok/s{per_seq}")
    mem = memory_gb(dev)
    rows = out if is_batch else [out]
    out = rows[0]
    sample = tok.decode(out)

    # lossless check for batching / speculative decoding: each row must equal that prompt ALONE through "fast"
    match_b1 = None
    if is_batch or a.variant == "spec":
        single = GENERATORS["fast"]
        per_row = []
        for i, row in enumerate(rows):
            ref1, _ = single(model, prompt[i:i + 1], a.gen)
            per_row.append(next((j for j, (x, y) in enumerate(zip(ref1, row)) if x != y), len(row)))
        match_b1 = min(per_row)
        print(f"rows matching batch-1 'fast' (leading tokens, of {a.gen}): {per_row}")

    ppl = float("nan")
    if not a.no_ppl:
        print("perplexity...")
        ppl = perplexity(model, tok, dev, n_tokens=a.ppl_tokens,
                         path="fast" if a.variant in ("fast", "batch", "spec") else "engine")

    ttft, decode, e2e = (statistics.median(x) for x in (ttfts, decodes, e2es))
    jpt = a.watts / e2e
    inr = inr_per_1m(jpt, a.inr_per_kwh)

    con = connect(a.inr_per_kwh)
    # quality check #2: how many leading greedy tokens match the latest fp32 run of the same setup
    match = None
    ref = con.execute(
        "select tokens from runs where dtype='fp32' and tokens is not null and prompt_len=? and gen_len=?"
        " order by id desc limit 1", (a.prompt_len, a.gen)).fetchone()
    if ref and a.dtype != "fp32":
        ref = json.loads(ref[0])
        match = next((i for i, (x, y) in enumerate(zip(ref, out)) if x != y), min(len(ref), len(out)))
    con.execute(
        "insert into runs (ts, model, variant, dtype, device, prompt_len, gen_len, runs, ttft_s,"
        " decode_tok_s, e2e_tok_s, mem_gb, ppl, usd_per_1m, j_per_tok, sample, notes, inr_per_1m, watts,"
        " tokens, match_fp32, batch, match_b1) values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (dt.datetime.now().isoformat(timespec="seconds"), a.model, a.variant, a.dtype, str(dev),
         a.prompt_len, a.gen, a.runs, ttft, decode, e2e, mem, ppl, None, jpt, sample, a.notes,
         inr, a.watts, json.dumps(out), match, B, match_b1),
    )
    con.commit()

    print(json.dumps({
        "variant": a.variant, "dtype": a.dtype, "ttft_s": round(ttft, 3),
        "decode_tok_s": round(decode, 2), "e2e_tok_s": round(e2e, 2), "mem_gb": round(mem, 2),
        "ppl": round(ppl, 3), "inr_per_1M_tok": round(inr, 2), "J_per_tok": round(jpt, 2),
        "tokens_matching_fp32": match, "batch": B, "min_tokens_matching_batch1": match_b1,
    }, indent=2))
    print("sample:", repr(sample[:200]))


if __name__ == "__main__":
    main()
