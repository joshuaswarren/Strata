// ink_dflash2_common.glsl - DFlash2 block-diffusion drafter prelude (Vulkan GLSL).
// Constants + helpers shared by the df2_* kernels. Exact port of the preamble of
// engine/src/inkling2/metal/ink_metal_dflash2.metal (itself a port of
// cuda/ink_dflash2_kernels.cuh):
//   - 5 non-causal SWA-2048 layers (32Q / 8KV x 128, SwiGLU 6912, RoPE theta=1e4)
//   - 2-tap group-16 dynamic causal convs along the 8-row draft block
//   - 4 target taps [5, 23, 41, final_norm] -> fc [2304, 9216] -> hidden_norm
//   - single-DRAM-pass Q8_ROW unembed screen -> exact Top-16 + softcapped tail
//   - sequential 7-step rank-256 bilinear candidate selector
#define DF2_H 2304
#define DF2_Q 4096
#define DF2_KV 1024
#define DF2_FF 6912
#define DF2_DYN 576
#define DF2_RANK 256
#define DF2_TOPK 16
#define DF2_WIN 2048
#define DF2_RING 2112
#define DF2_CAP 30.0
#define DF2_EPS 1e-6

float df2_bf16f(uint b) { return uintBitsToFloat(b << 16); }
vec4 df2_bf16x4(u16vec4 b) {
    return vec4(df2_bf16f(uint(b.x)), df2_bf16f(uint(b.y)),
                df2_bf16f(uint(b.z)), df2_bf16f(uint(b.w)));
}
float df2_softcap(float x, float cap) {
    return cap * tanh(clamp(x / cap, -15.0, 15.0));
}
bool df2_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// threadgroup-wide max over 256 threads; reuses the ops_tg_sum scratch array
// (same layout: 8 per-subgroup slots, exclusive ownership, one barrier).
float df2_tg_max256(float v, uint tid) {
    v = sg32_maxf(v);
    barrier();
    if ((tid & 31u) == 0u) tg_sh_sum[tid >> 5] = v;
    barrier();
    float r = tg_sh_sum[0];
    for (int i = 1; i < 8; ++i) r = max(r, tg_sh_sum[i]);
    return r;
}
