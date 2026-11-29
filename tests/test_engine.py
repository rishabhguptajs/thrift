"""Fast CPU check that our engine matches HF on a tiny random Qwen3.5 (no download, ~seconds).

    uv run python tests/test_engine.py
"""
import sys
from pathlib import Path

import torch
from transformers import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab.engine import Cache, forward  # noqa: E402
from lab.generate import (generate_batch, generate_batch_eager, generate_cached, generate_fast,  # noqa: E402
                          generate_fast_eager, generate_naive)


def tiny_model(linear_k_heads: int = 4, linear_v_heads: int = 4):
    cfg = Qwen3_5TextConfig(
        vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=linear_k_heads, linear_num_value_heads=linear_v_heads, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4, full_attention_interval=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1],
                         "mrope_interleaved": True},
    )
    torch.manual_seed(0)
    m = Qwen3_5ForCausalLM(cfg).eval()
    # random init leaves some norm weights at 0 / identical; perturb so the test is meaningful
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return m


def random_mtp(m):
    """MTP-head tensors shaped for the tiny config (the tiny model has none). Guess quality doesn't matter
    for the lossless check: whatever the drafter says, the output must equal plain greedy decoding."""
    c = m.config
    H, I, D, nh, kvh = c.hidden_size, c.intermediate_size, c.head_dim, c.num_attention_heads, c.num_key_value_heads
    g = torch.Generator().manual_seed(5)
    r = lambda *s: torch.randn(*s, generator=g) * 0.05                     # noqa: E731
    L = "layers.0."
    return {"fc.weight": r(H, 2 * H), "pre_fc_norm_embedding.weight": r(H), "pre_fc_norm_hidden.weight": r(H),
            "norm.weight": r(H), L + "input_layernorm.weight": r(H), L + "post_attention_layernorm.weight": r(H),
            L + "self_attn.q_proj.weight": r(2 * nh * D, H), L + "self_attn.k_proj.weight": r(kvh * D, H),
            L + "self_attn.v_proj.weight": r(kvh * D, H), L + "self_attn.o_proj.weight": r(H, nh * D),
            L + "self_attn.q_norm.weight": r(D), L + "self_attn.k_norm.weight": r(D),
            L + "mlp.gate_proj.weight": r(I, H), L + "mlp.up_proj.weight": r(I, H), L + "mlp.down_proj.weight": r(H, I)}


class OracleDrafter:
    """Guesses from the known answer, so multi-token accepts happen; wrong_every=n spoils one guess every n
    rounds, so partial accepts (and the DeltaNet state rollback) happen too."""

    def __init__(self, full: list, wrong_every: int = 0):
        self.full, self.wrong_every, self.calls = full, wrong_every, 0

    def reset(self, cache):
        pass

    def propose(self, h, next_tok, pos, k, kern):
        self.calls += 1
        p = pos + next_tok.shape[1]                                        # position of the pending token
        g = [self.full[p + 1 + j] if p + 1 + j < len(self.full) else 0 for j in range(k)]
        if self.wrong_every and self.calls % self.wrong_every == 0:
            g[self.calls % k] = (g[self.calls % k] + 1) % 512
        return torch.tensor([g], device=h.device)


def check_spec(m, ids, compiled, metal, ks=(1, 2, 4), tag=""):
    """Speculative decoding (step 5) must give exactly the tokens of plain greedy "fast" decoding."""
    from lab.spec import MTPDrafter, generate_spec
    ref, _ = generate_fast(m, ids, 24, compiled=compiled, metal=metal)
    full = ids[0].tolist() + ref
    for name, dr in (("mtp", MTPDrafter(m, random_mtp(m))), ("oracle", OracleDrafter(full)),
                     ("oracle-half", OracleDrafter(full, 2))):
        for k in ks:
            out, _ = generate_spec(m, ids, 24, k=k, drafter=dr, compiled=compiled, metal=metal)
            assert out == ref, (tag, name, k, out, ref)
        print(f"{tag}spec ({name}, k={ks}) == fast; last accept rate {generate_spec.last_stats['accept_rate']:.2f}")


def check_serve(m, compiled, metal, tag=""):
    """Continuous batching (step 6): 7 requests, different prompt AND reply lengths, 3 slots, joining and leaving
    mid-flight. Every request must get exactly the tokens it gets when run alone. Also the static-batching mode."""
    from lab.serve import Request, Server
    dev = m.lm_head.weight.device
    g = torch.Generator().manual_seed(7)
    specs = [(int(torch.randint(5, 30, (1,), generator=g)), int(torch.randint(1, 20, (1,), generator=g)))
             for _ in range(7)]
    prompts = [torch.randint(0, 512, (T,), generator=g).to(dev) for T, _ in specs]
    alone = [generate_fast(m, p[None], n, compiled=compiled, metal=metal)[0] for p, (_, n) in zip(prompts, specs)]
    for static in (False, True):
        srv = Server(m, slots=3, max_len=64, compiled=compiled, metal=metal, static=static)
        for i, (p, (_, n)) in enumerate(zip(prompts, specs)):
            srv.submit(Request(prompt=p, max_new=n, rid=i))
        got = [r.tokens for r in srv.run()]
        assert got == alone, (tag, static, got, alone)
        print(f"{tag}{'static' if static else 'continuous'} batching, 7 mixed requests in 3 slots == each alone "
              f"({srv.steps} decode steps)")


def check_chunked_prefill(m, compiled, metal, tag=""):
    """Step 8: reading a prompt in chunks (carrying DeltaNet state + conv window + K/V across chunks) must give
    the same continuation as reading it in one go. Chunk sizes that do and don't divide the prompt length."""
    from lab.fast import FastCache, decode_step, prefill_chunked
    dev = m.lm_head.weight.device
    torch.manual_seed(11)
    ids = torch.randint(0, 512, (1, 45)).to(dev)
    ref, _ = generate_fast(m, ids, 12, compiled=compiled, metal=metal)
    for chunk in (8, 16, 45):
        cache = FastCache.empty(m, 60, dev)
        nxt = prefill_chunked(m, ids, cache, chunk=chunk, compiled=compiled)
        out = [nxt.item()]
        for _ in range(11):
            nxt = decode_step(m, nxt, cache, compiled=compiled, metal=metal)
            out.append(nxt.item())
        assert out == ref, (tag, chunk, out, ref)
    print(f"{tag}chunked prefill (chunks 8/16/45 of a 45-token prompt) == one-shot prefill")


def check_long_kv_attention(m, compiled, metal, tag=""):
    """Step 8 fix: the grouped-matmul decode attention (used for long caches) must give the same tokens as SDPA.
    Force it on for a short context by lowering the threshold."""
    from lab import fast
    dev = m.lm_head.weight.device
    torch.manual_seed(13)
    ids = torch.randint(0, 512, (1, 30)).to(dev)
    ref, _ = generate_fast(m, ids, 16, compiled=compiled, metal=metal)
    old, fast.LONG_KV = fast.LONG_KV, 0
    try:
        out, _ = generate_fast(m, ids, 16, compiled=compiled, metal=metal)
    finally:
        fast.LONG_KV = old
    assert out == ref, (tag, out, ref)
    print(f"{tag}grouped-matmul decode attention == SDPA")


@torch.inference_mode()
def main():
    m = tiny_model()
    print("layer types:", m.config.layer_types)
    ids = torch.randint(0, 512, (1, 37))

    ref = m(input_ids=ids, use_cache=False).logits
    ours = forward(m, ids, cache=None, last_only=False)
    err = (ref - ours).abs().max().item()
    print(f"full-sequence logits max |diff| vs HF: {err:.2e}")
    assert err < 1e-4, err

    # prefill 30 tokens, then decode the remaining 7 one by one: must equal the full pass
    cache = Cache.empty(len(m.model.layers))
    forward(m, ids[:, :30], cache)
    steps = [forward(m, ids[:, i:i + 1], cache) for i in range(30, 37)]
    err = max((s[:, -1] - ref[:, i]).abs().max().item() for s, i in zip(steps, range(30, 37)))
    print(f"cached decode logits max |diff| vs full pass: {err:.2e}")
    assert err < 1e-4, err
    print("cache bytes:", cache.nbytes())

    a, _ = generate_naive(m, ids[:, :20], 16)
    b, _ = generate_cached(m, ids[:, :20], 16)
    print("naive :", a)
    print("cached:", b)
    assert a == b

    # step 2: half precision must run, stay finite, and stay close to fp32
    for dt in (torch.bfloat16, torch.float16):
        mh = tiny_model().to(dt)
        lo = forward(mh, ids, cache=None, last_only=False).float()
        assert torch.isfinite(lo).all(), dt
        err = (lo - ref).abs().max().item() / ref.abs().max().item()
        c, _ = generate_cached(mh, ids[:, :20], 16)
        same = next((i for i, (x, y) in enumerate(zip(a, c)) if x != y), len(a))
        print(f"{dt}: rel max |diff| vs fp32 {err:.2e}, {same}/16 greedy tokens match fp32,"
              f" recurrent state dtype {generate_cached.last_cache.layers[0].recurrent_state.dtype}")
        assert err < 0.05, err

    # step 4b: the fast prefill must give the same logits at EVERY position as the engine (and HF), batched,
    # for both head configs; and decoding after it must continue correctly (checked by the generators below)
    from lab.fast import FastCache, prefill_hidden
    torch.manual_seed(3)
    pb = torch.randint(0, 512, (3, 37))
    for mm in (m, tiny_model(linear_k_heads=2, linear_v_heads=4)):
        ref_b = forward(mm, pb, cache=None, last_only=False)
        h = prefill_hidden(mm, pb, FastCache.empty(mm, 40, pb.device, batch=3), compiled=False)
        err = (torch.nn.functional.linear(h, mm.lm_head.weight) - ref_b).abs().max().item()
        print(f"fast prefill (B=3) logits max |diff| vs engine: {err:.2e}")
        assert err < 1e-4, err

    # step 3: the "fast" decode path must produce the SAME greedy tokens as "cached" (fp32).
    # On CPU we test the hand-fused eager code; torch.compile + the Metal kernel are tested on MPS below
    # (compiling for CPU needs a C++ toolchain and takes ~20 s, which this quick test avoids).
    d, _ = generate_fast_eager(m, ids[:, :20], 16)
    print("fast_eager:", d)
    assert d == a
    # a config where DeltaNet value heads share key heads (Hk=2 < Hv=4), like larger Qwen3.5 sizes:
    # exercises the repeat_interleave branch of the decode step
    mg = tiny_model(linear_k_heads=2, linear_v_heads=4)
    ref_g, _ = generate_cached(mg, ids[:, :20], 16)
    out_g, _ = generate_fast_eager(mg, ids[:, :20], 16)
    print("Hk<Hv cached / fast_eager equal:", ref_g == out_g)
    assert ref_g == out_g

    # step 4 (batching): B different prompts generated TOGETHER must give, row for row, the same tokens
    # as each prompt generated alone. Both configs, fp32.
    torch.manual_seed(2)
    prompts = torch.randint(0, 512, (3, 20))
    for mm in (m, mg):
        rows, _ = generate_batch_eager(mm, prompts, 16)
        alone = [generate_fast_eager(mm, prompts[i:i + 1], 16)[0] for i in range(3)]
        print("batch of 3 == each alone:", rows == alone)
        assert rows == alone

    # step 5: speculative decoding, both configs, any drafter -> same tokens as greedy
    for mm in (m, mg):
        check_spec(mm, ids[:, :20], compiled=False, metal=False)
        check_serve(mm, compiled=False, metal=False)
        check_chunked_prefill(mm, compiled=False, metal=False)
        check_long_kv_attention(mm, compiled=False, metal=False)

    if torch.backends.mps.is_available():
        mps_checks(ids)
    else:
        print("(MPS not available: skipped torch.compile + Metal kernel checks)")
    print("PASS")


def mps_checks(ids):
    """fp32 on the Apple GPU: Metal delta-rule kernel vs the PyTorch version, then full "fast" generation."""
    from lab import fast, metal_kernels

    dev = torch.device("mps")
    torch.manual_seed(1)
    B, H, dk, dv = 1, 4, 16, 16
    S = torch.randn(B, H, dk, dv, device=dev) * 0.1
    k = torch.nn.functional.normalize(torch.randn(B, H, dk, device=dev), dim=-1)
    q = torch.nn.functional.normalize(torch.randn(B, H, dk, device=dev), dim=-1) / dk ** 0.5
    v, g, beta = torch.randn(B, H, dv, device=dev), -torch.rand(B, H, device=dev), torch.rand(B, H, device=dev)
    S_ref, S_metal = S.clone(), S.clone()
    o_ref = fast.delta_rule_step(q, k, v, g, beta, S_ref)
    o_metal = metal_kernels.delta_rule_step_metal(q, k, v, g, beta, S_metal)
    err = max((o_ref - o_metal).abs().max().item(), (S_ref - S_metal).abs().max().item())
    print(f"metal delta-rule kernel max |diff| vs torch: {err:.2e}")
    assert err < 1e-5, err

    from lab.fast import FastCache, prefill_hidden
    for kh, vh in ((4, 4), (2, 4)):
        m = tiny_model(kh, vh).to(dev)
        # compiled prefill (torch.compile'd chunked DeltaNet etc.) vs the engine, all positions, batch of 3
        pb = torch.randint(0, 512, (3, 37)).to(dev)
        ref_b = forward(m, pb, cache=None, last_only=False)
        h = prefill_hidden(m, pb, FastCache.empty(m, 40, dev, batch=3), compiled=True)
        err = (torch.nn.functional.linear(h, m.lm_head.weight) - ref_b).abs().max().item()
        print(f"mps fp32 Hk={kh} Hv={vh}: compiled prefill logits max |diff| vs engine: {err:.2e}")
        assert err < 1e-4, err
        x = ids[:, :20].to(dev)
        ref, _ = generate_cached(m, x, 16)
        out, _ = generate_fast(m, x, 16)              # torch.compile + Metal kernel
        print(f"mps fp32 Hk={kh} Hv={vh}: fast == cached: {out == ref}")
        assert out == ref
        # batching on the GPU, compiled + Metal kernel (B*H heads in one kernel launch)
        torch.manual_seed(2)
        prompts = torch.randint(0, 512, (4, 20)).to(dev)
        rows, _ = generate_batch(m, prompts, 16)
        alone = [generate_fast(m, prompts[i:i + 1], 16)[0] for i in range(4)]
        print(f"mps fp32 Hk={kh} Hv={vh}: batch of 4 == each alone: {rows == alone}")
        assert rows == alone
        check_spec(m, x, compiled=True, metal=True, ks=(1, 3), tag=f"mps fp32 Hk={kh} Hv={vh}: ")
        check_serve(m, compiled=True, metal=True, tag=f"mps fp32 Hk={kh} Hv={vh}: ")
        check_chunked_prefill(m, compiled=True, metal=True, tag=f"mps fp32 Hk={kh} Hv={vh}: ")
        check_long_kv_attention(m, compiled=True, metal=True, tag=f"mps fp32 Hk={kh} Hv={vh}: ")


if __name__ == "__main__":
    main()
