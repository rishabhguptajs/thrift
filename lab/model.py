"""Load Qwen3.5 as a text-only causal LM (vision tower and MTP head are skipped)."""
import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

MODEL_ID = "Qwen/Qwen3.5-2B-Base"

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load(model_id: str = MODEL_ID, dtype: str = "fp32", device: str | None = None):
    dev = torch.device(device) if device else pick_device()
    tok = AutoTokenizer.from_pretrained(model_id)
    model = Qwen3_5ForCausalLM.from_pretrained(model_id, dtype=DTYPES[dtype])
    model.to(dev).eval()
    return model, tok, dev


def param_count(model) -> int:
    return sum(p.numel() for p in model.parameters())
