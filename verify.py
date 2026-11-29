"""Correctness check: a generator must produce the same greedy tokens as HF's reference generate().

Run after every new optimization:
    uv run python verify.py --variant naive --dtype fp32
Lossy steps (quantization, pruning) won't match exactly; for those, report how many leading tokens match
and rely on perplexity instead.
"""
import argparse

import torch

from lab.generate import GENERATORS
from lab.model import MODEL_ID, load
from bench import build_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="naive", choices=list(GENERATORS))
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--gen", type=int, default=24)
    a = ap.parse_args()

    model, tok, dev = load(MODEL_ID, a.dtype)
    prompt = build_prompt(tok, a.prompt_len, dev)

    with torch.inference_mode():
        ref = model.generate(prompt, max_new_tokens=a.gen, do_sample=False)[0, prompt.shape[1]:].tolist()
    ours, _ = GENERATORS[a.variant](model, prompt, a.gen)

    match = next((i for i, (x, y) in enumerate(zip(ref, ours)) if x != y), len(ref))
    print("reference:", repr(tok.decode(ref)))
    print("ours     :", repr(tok.decode(ours)))
    print(f"{match}/{len(ref)} leading tokens match -> {'PASS' if match == len(ref) else 'DIFF'}")

    cache = getattr(GENERATORS[a.variant], "last_cache", None)
    if cache is not None:
        sizes = {k: f"{v / 1e6:.2f} MB" for k, v in cache.nbytes().items()}
        print(f"cache after {cache.seen} tokens: {sizes}")


if __name__ == "__main__":
    main()
