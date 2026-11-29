"""Quality and resource metrics."""
import math

import torch


def wikitext_ids(tok, n_tokens: int) -> torch.Tensor:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(t for t in ds["text"][:2000] if t.strip())
    return tok(text, return_tensors="pt").input_ids[:, :n_tokens]


@torch.inference_mode()
def perplexity(model, tok, device, n_tokens: int = 4096, window: int = 512, path: str = "engine") -> float:
    """Perplexity over non-overlapping windows of WikiText-2 test. Lower is better.

    This is the quality guard: a speed trick that raises this noticeably is costing quality.
    """
    from lab.engine import forward

    ids = wikitext_ids(tok, n_tokens)
    nll, count = 0.0, 0
    for i in range(0, ids.shape[1] - 1, window):
        chunk = ids[:, i : i + window].to(device)
        if chunk.shape[1] < 2:
            break
        # through OUR forward pass, so engine-level changes (dtype handling, quantized kernels, ...) are measured
        if path == "fast":   # step 4b prefill (fused weights, compiled DeltaNet chunks, SDPA)
            from lab.fast import FastCache, prefill_hidden
            cache = FastCache.empty(model, chunk.shape[1] + 1, device)
            h = prefill_hidden(model, chunk, cache)
            logits = torch.nn.functional.linear(h, model.lm_head.weight).float()
        else:
            logits = forward(model, chunk, cache=None, last_only=False).float()
        loss = torch.nn.functional.cross_entropy(
            logits[0, :-1], chunk[0, 1:], reduction="sum"
        )
        nll += loss.item()
        count += chunk.shape[1] - 1
    return math.exp(nll / count)


def reset_peak_memory(device):
    if device.type == "mps":
        torch.mps.empty_cache()


def memory_gb(device) -> float:
    """Memory held by the Metal driver for this process (closest MPS has to 'peak')."""
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    return float("nan")
