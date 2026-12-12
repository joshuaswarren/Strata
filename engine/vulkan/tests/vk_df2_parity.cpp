// engine/vulkan/tests/vk_df2_parity.cpp - DFlash2 slice-1 parity: each ported
// df2_* GLSL kernel vs a CPU mirror of ink_metal_dflash2.metal semantics.
// int8/copy outputs must match bit-exact; f32/f16 outputs allow ulp variance
// (GPU inversesqrt/exp/pow/cos/sin vs libm) - max diffs are reported either way.
// Usage: vk_df2_parity [shader_dir]   (default: probes for ink_common.glsl)
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

constexpr int H = 2304, DYN = 576, KV = 1024, RING = 2112;
constexpr float EPS = 1e-6f;

float f16_to_f32(uint16_t h) { _Float16 v; std::memcpy(&v, &h, 2); return float(v); }
uint16_t f32_to_f16(float f) { _Float16 v = (_Float16)f; uint16_t h; std::memcpy(&h, &v, 2); return h; }
float bf16f(uint32_t b) { uint32_t u = b << 16; float f; std::memcpy(&f, &u, 4); return f; }

// Replicates ops_tg_sum: per-thread partials -> 32-lane xor butterfly -> serial
// merge of the 8 subgroup slots.
float cpu_tg_sum(const std::vector<float>& part, int nthr) {
    const int nw = (nthr + 31) / 32;
    float slots[8] = {};
    for (int sg = 0; sg < nw; ++sg) {
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = part[sg * 32 + l];
        for (int off : {1, 2, 4, 8, 16}) {
            float nv[32];
            for (int l = 0; l < 32; ++l) nv[l] = v[l] + v[l ^ off];
            std::memcpy(v, nv, sizeof v);
        }
        slots[sg] = v[0];
    }
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += slots[i];
    return r;
}
float cpu_rms_inv(const float* row, int n, int nthr) {
    std::vector<float> part(nthr, 0.0f);
    for (int tid = 0; tid < nthr; ++tid)
        for (int k = tid; k < n; k += nthr) part[tid] += row[k] * row[k];
    return 1.0f / std::sqrt(cpu_tg_sum(part, nthr) * (1.0f / n) + EPS);
}

uint32_t g_lcg = 0x9e3779b9u;
float frand() {
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return (float)(g_lcg >> 9) * (1.0f / 4194304.0f) - 0.5f;
}
std::vector<float> rnd_f32(size_t n, float mul = 4.0f) {
    std::vector<float> v(n);
    for (auto& x : v) x = frand() * mul;
    return v;
}
std::vector<uint8_t> rnd_u8(size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& x : v) x = (uint8_t)(frand() * 512.0f);
    return v;
}
std::vector<uint16_t> rnd_bf16(size_t n, float mul = 4.0f) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        float f = frand() * mul;
        uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t)(u >> 16);
    }
    return v;
}

int bad = 0;
void cmp_f32(const char* name, const float* got, const float* want, size_t n, float tol) {
    float mx = 0;
    int nb = 0;
    for (size_t i = 0; i < n; ++i) {
        float d = std::fabs(got[i] - want[i]);
        mx = std::max(mx, d);
        if (d > tol * std::max(1.0f, std::fabs(want[i])) && ++nb < 4)
            std::fprintf(stderr, "  %s[%zu]: %g != %g\n", name, i, got[i], want[i]);
    }
    std::fprintf(stderr, "  %-26s max|d| = %.3g  (%d over tol)\n", name, mx, nb);
    bad += nb;
}
void cmp_i8(const char* name, const int8_t* got, const int8_t* want, size_t n) {
    int nb = 0;
    for (size_t i = 0; i < n; ++i)
        if (got[i] != want[i] && ++nb < 4)
            std::fprintf(stderr, "  %s[%zu]: %d != %d\n", name, i, got[i], want[i]);
    std::fprintf(stderr, "  %-26s %d exact mismatches\n", name, nb);
    bad += nb;
}

bool read_all(const char* p, std::string& s) {
    FILE* f = std::fopen(p, "rb");
    if (!f) return false;
    char b[65536];
    size_t n;
    while ((n = std::fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    std::fclose(f);
    return true;
}

vk::Pipeline pipe(vk::Context& ctx, const std::string& sh, const std::string& pre,
                  const char* name) {
    static int lib = -1;
    static int init = 0;
    if (!init) {
        init = 1;
        std::vector<std::string> files = {
            "df2_bf16_to_q8row", "df2_copy_q8row_unembed", "df2_sk6_to_q8row",
            "df2_pack_taps4", "df2_ctx_kv_store", "df2_init_block_bf16",
            "df2_init_block_q8row", "df2_rms_norm", "df2_conv_pre",
            "df2_conv_post_add", "df2_swiglu"};
        std::vector<std::string> paths;
        for (auto& f : files) paths.push_back(sh + "/" + f + ".comp");
        std::string why;
        lib = ctx.compile_try(paths, pre, false, &why);
        if (lib < 0) {
            std::fprintf(stderr, "compile: %s\n", why.c_str());
            std::exit(2);
        }
    }
    return ctx.pipeline(lib, name);
}

vk::Dispatch mk(vk::Pipeline& p, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tg) {
    vk::Dispatch d;
    d.p = &p;
    d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
    d.tg[0] = tg; d.tg[1] = 1; d.tg[2] = 1;
    return d;
}

}  // namespace

int main(int argc, char** argv) {
    vk::Context ctx;
    std::string sh;
    if (argc > 1) sh = argv[1];
    else {
        for (const char* c : {"shaders/inkling2", "engine/vulkan/shaders/inkling2",
                              "../engine/vulkan/shaders/inkling2"}) {
            struct stat st;
            if (::stat((std::string(c) + "/ink_common.glsl").c_str(), &st) == 0) { sh = c; break; }
        }
    }
    if (sh.empty()) { std::fprintf(stderr, "ink_common.glsl not found\n"); return 2; }
    std::string pre;
    read_all((sh + "/ink_common.glsl").c_str(), pre);
    read_all((sh + "/ink_dflash2_common.glsl").c_str(), pre);
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());

    // ---- df2_bf16_to_q8row -------------------------------------------------
    {
        const int N = 3, K = 2304;
        auto src = rnd_bf16((size_t)N * K);
        vk::Buffer bsrc = ctx.alloc(src.size() * 2);
        vk::Buffer bq = ctx.alloc((size_t)N * K);
        vk::Buffer bs = ctx.alloc(N * 4);
        std::memcpy(bsrc.ptr, src.data(), src.size() * 2);
        vk::Pipeline p = pipe(ctx, sh, pre, "df2_bf16_to_q8row");
        auto d = mk(p, N, 1, 1, 256);
        d.args = {vk::Arg::B(bsrc), vk::Arg::B(bq), vk::Arg::B(bs), vk::Arg::V(N), vk::Arg::V(K)};
        ctx.run({d});
        // CPU mirror
        std::vector<int8_t> wq((size_t)N * K);
        std::vector<float> ws(N);
        for (int r = 0; r < N; ++r) {
            float gmx = 0;
            for (int k = 0; k < K; ++k) gmx = std::max(gmx, std::fabs(bf16f(src[r * K + k])));
            ws[r] = gmx > 0 ? gmx / 127.0f : 1.0f;
            float inv = gmx > 0 ? 127.0f / gmx : 0.0f;
            for (int k = 0; k < K; ++k)
                wq[r * K + k] = (int8_t)std::clamp((int)std::rint(bf16f(src[r * K + k]) * inv), -127, 127);
        }
        std::fprintf(stderr, "df2_bf16_to_q8row:\n");
        cmp_f32("sc", bs.as<float>(), ws.data(), N, 0);
        cmp_i8("q", bq.as<int8_t>(), wq.data(), wq.size());
    }

    // ---- df2_copy_q8row_unembed --------------------------------------------
    {
        const int V = 4, V_pad = 8, K = 2304;
        std::vector<uint8_t> W((size_t)V_pad * 4 + (size_t)V_pad * K);
        auto sc = rnd_f32(V_pad, 0.05f);
        std::memcpy(W.data(), sc.data(), V_pad * 4);
        auto codes = rnd_u8((size_t)V_pad * K);
        std::memcpy(W.data() + V_pad * 4, codes.data(), codes.size());
        vk::Buffer bw = ctx.alloc(W.size());
        vk::Buffer bq = ctx.alloc((size_t)V * K);
        vk::Buffer bs = ctx.alloc(V * 4);
        std::memcpy(bw.ptr, W.data(), W.size());
        vk::Pipeline p = pipe(ctx, sh, pre, "df2_copy_q8row_unembed");
        auto d = mk(p, V, 1, 1, 256);
        d.args = {vk::Arg::B(bw), vk::Arg::B(bw, (size_t)V_pad * 4), vk::Arg::B(bq),
                  vk::Arg::B(bs), vk::Arg::V(V), vk::Arg::V(K)};
        ctx.run({d});
        std::fprintf(stderr, "df2_copy_q8row_unembed:\n");
        cmp_f32("sc", bs.as<float>(), sc.data(), V, 0);
        std::vector<int8_t> wq((size_t)V * K);
        for (int r = 0; r < V; ++r)
            for (int k = 0; k < K; ++k) wq[r * K + k] = (int8_t)codes[r * K + k];
        cmp_i8("q", bq.as<int8_t>(), wq.data(), wq.size());
    }

    // ---- df2_sk6_to_q8row ---------------------------------------------------
    {
        const int V = 2, K = 512, nsb = K >> 8;
        const size_t rowb = (size_t)nsb * 198;
        std::vector<uint8_t> W((size_t)V * rowb);
        for (int r = 0; r < V; ++r)
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = W.data() + r * rowb + sb * 198;
                for (int i = 0; i < 198; ++i) blk[i] = (uint8_t)(frand() * 512.0f);
                uint16_t h = f32_to_f16(0.5f + frand());
                blk[0] = (uint8_t)h; blk[1] = (uint8_t)(h >> 8);
            }
        vk::Buffer bw = ctx.alloc(W.size());
        vk::Buffer bq = ctx.alloc((size_t)V * K);
        vk::Buffer bs = ctx.alloc(V * 4);
        std::memcpy(bw.ptr, W.data(), W.size());
        vk::Pipeline p = pipe(ctx, sh, pre, "df2_sk6_to_q8row");
        auto d = mk(p, V, 1, 1, 256);
        d.args = {vk::Arg::B(bw), vk::Arg::B(bq), vk::Arg::B(bs), vk::Arg::V(V), vk::Arg::V(K)};
        ctx.run({d});
        auto sk6 = [&](int r, int col) {
            const int sbi = col >> 8, j = col & 255, g = j >> 6;
            const uint8_t* blk = W.data() + r * rowb + (size_t)sbi * 198;
            uint16_t d16 = (uint16_t)(blk[0] | (blk[1] << 8));
            float eff = f16_to_f32(d16) * (float(blk[2 + g]) * (1.0f / 255.0f));
            const uint8_t* pl = blk + 6;
            uint32_t lo = (uint32_t(pl[j >> 1]) >> ((j & 1) * 4)) & 15u;
            const uint8_t* ph = pl + 128;
            uint32_t hi = (uint32_t(ph[j >> 2]) >> ((j & 3) * 2)) & 3u;
            return (float(int(lo | (hi << 4))) - 31.5f) * eff;
        };
        std::vector<int8_t> wq((size_t)V * K);
        std::vector<float> ws(V);
        for (int r = 0; r < V; ++r) {
            float gmx = 0;
            for (int k = 0; k < K; ++k) gmx = std::max(gmx, std::fabs(sk6(r, k)));
            ws[r] = gmx > 0 ? gmx / 127.0f : 1.0f;
            float inv = gmx > 0 ? 127.0f / gmx : 0.0f;
            for (int k = 0; k < K; ++k)
                wq[r * K + k] = (int8_t)std::clamp((int)std::rint(sk6(r, k) * inv), -127, 127);
        }
        std::fprintf(stderr, "df2_sk6_to_q8row:\n");
        // gs*(1/255) can land 1 ulp off the CPU multiply under driver codegen
        // (same idiom as ink_moe_common.glsl's verified MoE path).
        cmp_f32("sc", bs.as<float>(), ws.data(), V, 1e-6f);
        cmp_i8("q", bq.as<int8_t>(), wq.data(), wq.size());
    }

    // ---- df2_pack_taps4 -----------------------------------------------------
    {
        const int M = 4, R = 2, row0 = 1, M_stride = M * H;
        auto taps3 = rnd_f32((size_t)3 * M_stride);
        auto hn = rnd_f32((size_t)M * H);
        vk::Buffer bt = ctx.alloc(taps3.size() * 4);
        vk::Buffer bh = ctx.alloc(hn.size() * 4);
        vk::Buffer bo = ctx.alloc((size_t)R * 9216 * 4);
        std::memcpy(bt.ptr, taps3.data(), taps3.size() * 4);
        std::memcpy(bh.ptr, hn.data(), hn.size() * 4);
        vk::Pipeline p = pipe(ctx, sh, pre, "df2_pack_taps4");
        auto d = mk(p, R, 1, 1, 256);
        d.args = {vk::Arg::B(bt), vk::Arg::B(bh), vk::Arg::B(bo), vk::Arg::V(M_stride), vk::Arg::V(row0)};
        ctx.run({d});
        std::vector<float> want((size_t)R * 9216);
        for (int r = 0; r < R; ++r) {
            int m = row0 + r;
            for (int i = 0; i < 3; ++i)
                for (int dd = 0; dd < H; ++dd)
                    want[r * 9216 + i * H + dd] = taps3[(size_t)i * M_stride + (size_t)m * H + dd];
            for (int dd = 0; dd < H; ++dd) want[r * 9216 + 3 * H + dd] = hn[(size_t)m * H + dd];
        }
        std::fprintf(stderr, "df2_pack_taps4:\n");
        cmp_f32("out", bo.as<float>(), want.data(), want.size(), 0);
    }

    // ---- df2_ctx_kv_store ---------------------------------------------------
    {
        const int R = 2, nslot = 4;
        auto kvin = rnd_f32((size_t)R * 2048);
        auto knorm = rnd_f32(128, 1.5f);
        for (auto& x : knorm) x = std::fabs(x) + 0.5f;
        std::vector<int> slots = {2, 0}, pos = {5, 2113};
        vk::Buffer bkv = ctx.alloc(kvin.size() * 4);
        vk::Buffer bkn = ctx.alloc(knorm.size() * 4);
        vk::Buffer brk = ctx.alloc((size_t)nslot * RING * KV * 2);
        vk::Buffer brv = ctx.alloc((size_t)nslot * RING * KV * 2);
        vk::Buffer bsl = ctx.alloc(slots.size() * 4);
        vk::Buffer bps = ctx.alloc(pos.size() * 4);
        std::memcpy(bkv.ptr, kvin.data(), kvin.size() * 4);
        std::memcpy(bkn.ptr, knorm.data(), knorm.size() * 4);
        std::memcpy(bsl.ptr, slots.data(), 8);
        std::memcpy(bps.ptr, pos.data(), 8);
        const float theta = 1e4f;
        vk::Pipeline p = pipe(ctx, sh, pre, "df2_ctx_kv_store");
        auto d = mk(p, R, 8, 1, 64);
        d.args = {vk::Arg::B(bkv), vk::Arg::B(bkn), vk::Arg::B(brk), vk::Arg::B(brv),
                  vk::Arg::B(bsl), vk::Arg::B(bps), vk::Arg::V(0), vk::Arg::V(theta)};
        ctx.run({d});
        std::vector<uint16_t> wk, wv;
        for (int r = 0; r < R; ++r) {
            int m = r, slot = slots[m], cell = pos[m] % RING;
            for (int h = 0; h < 8; ++h) {
                const float* kp = kvin.data() + (size_t)r * 2048 + h * 128;
                const float* vp = kp + 1024;
                float inv = cpu_rms_inv(kp, 128, 64);
                size_t dst = ((size_t)slot * RING + cell) * KV + h * 128;
                for (int t = 0; t < 64; ++t) {
                    float x0 = kp[t] * inv * knorm[t], x1 = kp[t + 64] * inv * knorm[t + 64];
                    float ang = float(pos[m]) * std::pow(theta, -float(2 * t) * (1.0f / 128.0f));
                    float cs = std::cos(ang), sn = std::sin(ang);
                    wk.resize(dst + 128); wv.resize(dst + 128);
                    wk[dst + t] = f32_to_f16(x0 * cs - x1 * sn);
                    wk[dst + t + 64] = f32_to_f16(x1 * cs + x0 * sn);
                    wv[dst + t] = f32_to_f16(vp[t]);
                    wv[dst + t + 64] = f32_to_f16(vp[t + 64]);
                }
            }
        }
        const uint16_t* gk = brk.as<uint16_t>();
        const uint16_t* gv = brv.as<uint16_t>();
        std::fprintf(stderr, "df2_ctx_kv_store:\n");
        // ring_k via cos/sin/pow: f16 compare as float, loose tol
        float mx = 0; int nb = 0;
        for (size_t i = 0; i < wk.size(); ++i) {
            float d = std::fabs(f16_to_f32(gk[i]) - f16_to_f32(wk[i]));
            mx = std::max(mx, d);
            if (d > 1e-2f && ++nb < 4) std::fprintf(stderr, "  ring_k[%zu]: %g != %g\n", i, f16_to_f32(gk[i]), f16_to_f32(wk[i]));
        }
        std::fprintf(stderr, "  %-26s max|d| = %.3g  (%d over tol)\n", "ring_k", mx, nb); bad += nb;
        int nbv = 0;
        for (size_t i = 0; i < wv.size(); ++i)
            if (gv[i] != wv[i] && ++nbv < 4) std::fprintf(stderr, "  ring_v[%zu]: %u != %u\n", i, gv[i], wv[i]);
        std::fprintf(stderr, "  %-26s %d exact mismatches\n", "ring_v", nbv); bad += nbv;
    }

    // ---- df2_init_block_bf16 + df2_init_block_q8row --------------------------
    for (int variant = 0; variant < 2; ++variant) {
        const int anchor = 2, V_pad = 8;
        auto norm_w = rnd_f32(H, 1.5f); for (auto& x : norm_w) x = std::fabs(x) + 0.4f;
        auto mask = rnd_f32(H);
        vk::Buffer bew, bnw = ctx.alloc(norm_w.size() * 4), bmk = ctx.alloc(mask.size() * 4);
        vk::Buffer bx = ctx.alloc((size_t)8 * H * 4);
        std::memcpy(bnw.ptr, norm_w.data(), norm_w.size() * 4);
        std::memcpy(bmk.ptr, mask.data(), mask.size() * 4);
        vk::Dispatch d;
        std::vector<float> row0(H);
        if (variant == 0) {
            auto ew = rnd_bf16((size_t)V_pad * H);
            bew = ctx.alloc(ew.size() * 2);
            std::memcpy(bew.ptr, ew.data(), ew.size() * 2);
            vk::Pipeline p = pipe(ctx, sh, pre, "df2_init_block_bf16");
            d = mk(p, 8, 1, 1, 256);
            d.args = {vk::Arg::B(bew), vk::Arg::B(bnw), vk::Arg::B(bmk), vk::Arg::B(bx), vk::Arg::V(anchor)};
            for (int k = 0; k < H; ++k) row0[k] = bf16f(ew[anchor * H + k]);
        } else {
            std::vector<uint8_t> W((size_t)V_pad * 4 + (size_t)V_pad * H);
            auto sc = rnd_f32(V_pad, 0.05f); for (auto& x : sc) x = std::fabs(x) + 0.01f;
            std::memcpy(W.data(), sc.data(), V_pad * 4);
            auto codes = rnd_u8((size_t)V_pad * H);
            std::memcpy(W.data() + V_pad * 4, codes.data(), codes.size());
            bew = ctx.alloc(W.size());
            std::memcpy(bew.ptr, W.data(), W.size());
            vk::Pipeline p = pipe(ctx, sh, pre, "df2_init_block_q8row");
            d = mk(p, 8, 1, 1, 256);
            d.args = {vk::Arg::B(bew), vk::Arg::B(bew, (size_t)V_pad * 4), vk::Arg::B(bnw),
                      vk::Arg::B(bmk), vk::Arg::B(bx), vk::Arg::V(anchor)};
            for (int k = 0; k < H; ++k)
                row0[k] = float((int8_t)codes[anchor * H + k]) * sc[anchor];
        }
        ctx.run({d});
        float inv = cpu_rms_inv(row0.data(), H, 256);
        std::vector<float> want((size_t)8 * H);
        for (int k = 0; k < H; ++k) want[k] = row0[k] * inv * norm_w[k];
        for (int r = 1; r < 8; ++r)
            for (int k = 0; k < H; ++k) want[r * H + k] = mask[k];
        std::fprintf(stderr, "%s:\n", variant ? "df2_init_block_q8row" : "df2_init_block_bf16");
        cmp_f32("x_out", bx.as<float>(), want.data(), want.size(), 1e-4f);
    }

    // ---- df2_rms_norm --------------------------------------------------------
    {
        const int R = 2;
        auto x = rnd_f32((size_t)R * H);
        auto w = rnd_f32(H, 1.5f); for (auto& v : w) v = std::fabs(v) + 0.4f;
        vk::Buffer bx = ctx.alloc(x.size() * 4), bw = ctx.alloc(w.size() * 4), by = ctx.alloc(x.size() * 4);
        std::memcpy(bx.ptr, x.data(), x.size() * 4);
        std::memcpy(bw.ptr, w.data(), w.size() * 4);
        vk::Pipeline p = pipe(ctx, sh, pre, "df2_rms_norm");
        auto d = mk(p, R, 1, 1, 256);
        d.args = {vk::Arg::B(bx), vk::Arg::B(bw), vk::Arg::B(by)};
        ctx.run({d});
        std::vector<float> want(x.size());
        for (int r = 0; r < R; ++r) {
            float inv = cpu_rms_inv(x.data() + r * H, H, 256);
            for (int k = 0; k < H; ++k) want[r * H + k] = x[r * H + k] * inv * w[k];
        }
        std::fprintf(stderr, "df2_rms_norm:\n");
        cmp_f32("y", by.as<float>(), want.data(), want.size(), 1e-4f);
    }

    // ---- df2_conv_pre + df2_conv_post_add ------------------------------------
    {
        auto xn = rnd_f32((size_t)8 * H), dyn = rnd_f32((size_t)8 * DYN), base = rnd_f32((size_t)4 * H);
        vk::Buffer bxn = ctx.alloc(xn.size() * 4), bdy = ctx.alloc(dyn.size() * 4);
        vk::Buffer bbs = ctx.alloc(base.size() * 4), bco = ctx.alloc(xn.size() * 4);
        std::memcpy(bxn.ptr, xn.data(), xn.size() * 4);
        std::memcpy(bdy.ptr, dyn.data(), dyn.size() * 4);
        std::memcpy(bbs.ptr, base.data(), base.size() * 4);
        vk::Pipeline p = pipe(ctx, sh, pre, "df2_conv_pre");
        auto d = mk(p, 8, 9, 1, 256);
        d.args = {vk::Arg::B(bxn), vk::Arg::B(bdy), vk::Arg::B(bbs), vk::Arg::B(bco)};
        ctx.run({d});
        std::vector<float> want(xn.size());
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < H; ++c) {
                int g = c >> 4;
                float v = (base[c] + dyn[r * DYN + g]) * xn[r * H + c];
                if (r > 0) v = std::fma(base[H + c] + dyn[r * DYN + 144 + g], xn[(r - 1) * H + c], v);
                want[r * H + c] = v;
            }
        std::fprintf(stderr, "df2_conv_pre:\n");
        cmp_f32("c_out", bco.as<float>(), want.data(), want.size(), 0);

        auto z = rnd_f32((size_t)8 * H);
        auto xio = rnd_f32((size_t)8 * H);
        std::vector<float> xio_ref = xio;
        vk::Buffer bx = ctx.alloc(xio.size() * 4), bz = ctx.alloc(z.size() * 4);
        std::memcpy(bx.ptr, xio.data(), xio.size() * 4);
        std::memcpy(bz.ptr, z.data(), z.size() * 4);
        vk::Pipeline p2 = pipe(ctx, sh, pre, "df2_conv_post_add");
        auto d2 = mk(p2, 8, 9, 1, 256);
        d2.args = {vk::Arg::B(bx), vk::Arg::B(bz), vk::Arg::B(bdy), vk::Arg::B(bbs)};
        ctx.run({d2});
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < H; ++c) {
                int g = c >> 4;
                float v = (base[2 * H + c] + dyn[r * DYN + 288 + g]) * z[r * H + c];
                if (r > 0) v = std::fma(base[3 * H + c] + dyn[r * DYN + 432 + g], z[(r - 1) * H + c], v);
                xio_ref[r * H + c] += v;
            }
        std::fprintf(stderr, "df2_conv_post_add:\n");
        cmp_f32("x_io", bx.as<float>(), xio_ref.data(), xio_ref.size(), 0);
    }

    // ---- df2_swiglu -----------------------------------------------------------
    {
        const int N = 1024;
        auto g = rnd_f32(N), u = rnd_f32(N);
        vk::Buffer bg = ctx.alloc(N * 4), bu = ctx.alloc(N * 4), bo = ctx.alloc(N * 4);
        std::memcpy(bg.ptr, g.data(), N * 4);
        std::memcpy(bu.ptr, u.data(), N * 4);
        vk::Pipeline p = pipe(ctx, sh, pre, "df2_swiglu");
        auto d = mk(p, (N + 255) / 256, 1, 1, 256);
        d.args = {vk::Arg::B(bg), vk::Arg::B(bu), vk::Arg::B(bo), vk::Arg::V(N)};
        ctx.run({d});
        std::vector<float> want(N);
        for (int i = 0; i < N; ++i) want[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
        std::fprintf(stderr, "df2_swiglu:\n");
        cmp_f32("out", bo.as<float>(), want.data(), N, 1e-5f);
    }

    if (bad) { std::fprintf(stderr, "FAIL: %d mismatches\n", bad); return 1; }
    std::fprintf(stderr, "ok\n");
    return 0;
}
