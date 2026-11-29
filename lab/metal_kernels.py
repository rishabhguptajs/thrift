"""Hand-written Metal kernel(s), compiled at runtime with torch.mps.compile_shader.

Why a custom kernel for the gated delta rule (decode step)?
  Per DeltaNet layer the recurrent state S is [16 heads, 128, 128] fp32 = 1 MB, and one token has to
      decay it, read it with k, write a rank-1 update into it, and read it with q.
  With PyTorch ops that is >= 4 kernels and ~6 MB of memory traffic (mul_, bmm, baddbmm_, bmm), each
  op making its own full pass over S. 18 layers x ~140 us ~= 2.5 ms per token (~6% of a step).
  But every column j of S can be handled completely on its own:
      pred_j  = sum_i k_i * (decay * S_ij)
      delta_j = (v_j - pred_j) * beta
      S_ij    = decay * S_ij + k_i * delta_j          (write back)
      out_j   = sum_i q_i * S_ij
  so ONE kernel can read S once into registers, do all four steps, and write it once: 2 MB of traffic.
  Measured: ~13-20 us per layer instead of ~140 us.

Thread layout: a threadgroup owns CB (=32) adjacent columns of one head and R (=8) row-slices.
  - 32 adjacent columns = 32 adjacent floats in memory -> one SIMD group reads a contiguous 128 B line.
  - each thread keeps its dk/R (=16) values of S in registers between the read and the write.
  - the two column sums (pred, out) are split over the R row-slices and added via threadgroup memory.
It's the same arithmetic as engine.delta_rule_step; only the order of the fp32 additions differs.
"""
import torch

R = 8  # row-slices per column

_SRC = """
#include <metal_stdlib>
using namespace metal;

// S: [BH, DK, DV] fp32, updated in place.  q, k: [BH, DK]   v, out: [BH, DV]   g, beta: [BH]  (all fp32)
kernel void delta_step(device float*       S    [[buffer(0)]],
                       constant float*     q    [[buffer(1)]],
                       constant float*     k    [[buffer(2)]],
                       constant float*     v    [[buffer(3)]],
                       constant float*     g    [[buffer(4)]],
                       constant float*     beta [[buffer(5)]],
                       device float*       out  [[buffer(6)]],
                       uint gid [[threadgroup_position_in_grid]],
                       uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float part[R][CB];                 // partial column sums, one row per row-slice
    const uint r = lid / CB;                       // which row-slice this thread owns
    const uint c = lid % CB;                       // which column inside this group's block
    const uint h = gid / (DV / CB);                // (batch*head) index
    const uint j = (gid % (DV / CB)) * CB + c;     // global column

    device float*   s  = S + (h * DK + r * ROWS) * DV + j;
    constant float* kh = k + h * DK + r * ROWS;
    constant float* qh = q + h * DK + r * ROWS;
    const float decay = exp(g[h]);

    // 1. read my ROWS values of S once, decay them, and start pred = k . S[:, j]
    float x[ROWS];
    float p = 0.0f;
    for (uint i = 0; i < ROWS; i++) { x[i] = s[i * DV] * decay; p += x[i] * kh[i]; }
    part[r][c] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float pred = 0.0f;
    for (uint t = 0; t < R; t++) pred += part[t][c];

    // 2. error-correcting write: S[:, j] += k * delta_j
    const float delta = (v[h * DV + j] - pred) * beta[h];
    threadgroup_barrier(mem_flags::mem_threadgroup);   // everyone has read `part` before we reuse it

    // 3. update + write back once, and read with q in the same pass
    float o = 0.0f;
    for (uint i = 0; i < ROWS; i++) { x[i] += kh[i] * delta; s[i * DV] = x[i]; o += x[i] * qh[i]; }
    part[r][c] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r == 0) {
        float acc = 0.0f;
        for (uint t = 0; t < R; t++) acc += part[t][c];
        out[h * DV + j] = acc;
    }
}
"""

_libs: dict = {}


def supported(dk: int, dv: int, device) -> bool:
    cb = min(32, dv)
    return device.type == "mps" and dk % R == 0 and dv % cb == 0 and hasattr(torch.mps, "compile_shader")


def _lib(dk: int, dv: int):
    """Compile (once per shape) with the sizes baked in as constants, so loops have fixed trip counts."""
    key = (dk, dv)
    if key not in _libs:
        cb = min(32, dv)
        header = f"#define DK {dk}\n#define DV {dv}\n#define R {R}\n#define ROWS {dk // R}\n#define CB {cb}\n"
        _libs[key] = (torch.mps.compile_shader(header + _SRC), cb)
    return _libs[key]


def delta_rule_step_metal(q, k, v, g, beta, S):
    """Drop-in for fast.delta_rule_step on MPS. Same shapes: q,k [B,H,dk], v [B,H,dv], g,beta [B,H],
    S [B,H,dk,dv] fp32 contiguous (updated in place). Returns out [B,H,dv] fp32."""
    B, H, dk = k.shape
    dv = v.shape[-1]
    assert S.dtype == torch.float32 and S.is_contiguous()
    lib, cb = _lib(dk, dv)
    out = torch.empty(B, H, dv, device=S.device, dtype=torch.float32)
    lib.delta_step(S, q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous(),
                   out, threads=B * H * dv * R, group_size=cb * R)
    return out
