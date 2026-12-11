// vk_cat_mv_test.cpp - isolate ink_linear_cat_mv vs native mv1 kernels.
// Sections mimic the failing {wq(Q8), wv(BF16), gate(Q8)} pattern: 3 sections,
// Q8 sections write one y buffer (slices), BF16 writes another. Compares each
// section output byte-exact against the native kernels on the same data.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());

    const int K = 2304;                   // model dims
    const int n0 = 3072, n1 = 1024, n2 = 3072;
    // x input (shared, x_fi=0)
    std::vector<float> x(K);
    for (int i = 0; i < K; ++i) x[i] = std::sin((float)i * 0.37f + 0.2f);

    // Q8ROW layout: [n f32 scales][n*K int8 codes]
    auto mk_q8 = [&](int n, int seed) {
        std::vector<uint8_t> b((size_t)n * 4 + (size_t)n * K);
        float* sc = (float*)b.data();
        for (int r = 0; r < n; ++r) sc[r] = 0.01f * (float)((r + seed) % 7 + 1);
        int8_t* w = (int8_t*)(b.data() + (size_t)n * 4);
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < K; ++k) w[(size_t)r * K + k] = (int8_t)((r * 31 + k * 7 + seed) % 17 - 8);
        return b;
    };
    // BF16: n*K u16
    auto mk_bf = [&](int n, int seed) {
        std::vector<uint16_t> b((size_t)n * K);
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < K; ++k) {
                float v = 0.02f * (float)(((r * 13 + k * 5 + seed) % 11) - 5);
                uint32_t u; std::memcpy(&u, &v, 4);
                b[(size_t)r * K + k] = (uint16_t)(u >> 16);
            }
        return b;
    };
    std::vector<uint8_t> w0 = mk_q8(n0, 1);
    std::vector<uint16_t> w1 = mk_bf(n1, 2);
    std::vector<uint8_t> w2 = mk_q8(n2, 3);

    vk::Buffer bx  = ctx.alloc(K * 4);
    vk::Buffer bw0 = ctx.alloc(w0.size());
    vk::Buffer bw1 = ctx.alloc(w1.size() * 2);
    vk::Buffer bw2 = ctx.alloc(w2.size());
    vk::Buffer by0 = ctx.alloc((n0 + n2) * 4);
    vk::Buffer by1 = ctx.alloc(n1 * 4);
    // reference outputs
    vk::Buffer br0 = ctx.alloc(n0 * 4);
    vk::Buffer br1 = ctx.alloc(n1 * 4);
    vk::Buffer br2 = ctx.alloc(n2 * 4);
    std::memcpy(bx.ptr, x.data(), K * 4);
    std::memcpy(bw0.ptr, w0.data(), w0.size());
    std::memcpy(bw1.ptr, w1.data(), w1.size() * 2);
    std::memcpy(bw2.ptr, w2.data(), w2.size());

    ctx.kernel_dir = getenv("INK_VK_SHADER_DIR") ? getenv("INK_VK_SHADER_DIR") : "shaders";
    std::string pre;
    {
        FILE* f = fopen((ctx.kernel_dir + "/ink_common.glsl").c_str(), "rb");
        char buf[65536]; size_t nr = fread(buf, 1, sizeof(buf) - 1, f); fclose(f);
        pre.assign(buf, nr);
    }
    int lib = ctx.compile({"ink_linear_cat_mv.comp", "ink_linear_q8row_mv1.comp",
                           "ink_linear_bf16_mv1.comp"}, pre);
    vk::Pipeline pcat = ctx.pipeline(lib, "ink_linear_cat_mv");
    vk::Pipeline pq8  = ctx.pipeline(lib, "ink_linear_q8row_mv1");
    vk::Pipeline pbf  = ctx.pipeline(lib, "ink_linear_bf16_mv1");

    // native refs
    auto nat = [&](vk::Pipeline& p, vk::Buffer& w, vk::Buffer& y, int n) {
        vk::Dispatch d;
        d.barrier = true;
        d.p = &p; d.grid[0] = (uint32_t)((n + 31) / 32); d.tg[0] = 256;
        d.args = {vk::Arg::B(w), vk::Arg::B(bx), vk::Arg::B(y),
                  vk::Arg::V(n), vk::Arg::V(K), vk::Arg::V(1)};
        ctx.run({d});
    };
    nat(pq8, bw0, br0, n0);
    nat(pbf, bw1, br1, n1);
    nat(pq8, bw2, br2, n2);

    // cat: 3 sections, y0=[sec0|sec2], y1=[sec1]
    {
        vk::Dispatch d;
        d.barrier = true;
        d.p = &pcat;
        const int m = 3, nrows = n0 + n1 + n2;
        d.grid[0] = (uint32_t)((nrows + 31) / 32); d.tg[0] = 256;
        vk::Buffer* ws[6] = {&bw0, &bw1, &bw2, &bw2, &bw2, &bw2};
        for (int j = 0; j < 6; ++j) d.args.push_back(vk::Arg::B(*ws[j]));
        d.args.push_back(vk::Arg::B(bx));
        vk::Buffer* ys[8] = {&by0, &by1, &by0, &by0, &by0, &by0, &by0, &by0};
        for (int i = 0; i < 8; ++i) d.args.push_back(vk::Arg::B(*ys[i]));
        d.args.push_back(vk::Arg::V(m));
        d.args.push_back(vk::Arg::V(K));
        d.args.push_back(vk::Arg::V(1));
        d.args.push_back(vk::Arg::V(nrows));
        int secs[3][4] = {{0, 0}, {0, 1}, {0, 0}};
        int fns[3] = {0, 2, 0};
        int ns[3] = {n0, n1, n2};
        int yfis[3] = {0, 0, n0};
        for (int j = 0; j < 3; ++j) {
            d.args.push_back(vk::Arg::V(0));                                   // x_fi
            d.args.push_back(vk::Arg::V((secs[j][1] << 28) | yfis[j]));        // sel|yfi
            d.args.push_back(vk::Arg::V((fns[j] << 28) | ns[j]));              // fmt|n
            d.args.push_back(vk::Arg::V(0));
        }
        ctx.run({d});
    }

    int bad = 0;
    auto chk = [&](const char* nm, vk::Buffer& got, vk::Buffer& ref, int off, int n) {
        for (int i = 0; i < n; ++i)
            if (got.as<float>()[off + i] != ref.as<float>()[i] && ++bad < 8)
                std::fprintf(stderr, "%s[%d]: got %g want %g\n", nm, i,
                             got.as<float>()[off + i], ref.as<float>()[i]);
    };
    chk("sec0->y0[0]", by0, br0, 0, n0);
    chk("sec1->y1[0]", by1, br1, 0, n1);
    chk("sec2->y0[n0]", by0, br2, n0, n2);
    if (bad) { std::fprintf(stderr, "FAIL: %d\n", bad); return 1; }
    std::fprintf(stderr, "PASS\n");
    // second phase: same 3 sections but weights sit at nonzero offsets inside
    // ONE shared buffer (replicates the model's sec1 arena args)
    {
        const size_t o0 = 512, o1 = 4096, o2 = 8192;
        vk::Buffer bw = ctx.alloc(16384);
        std::memcpy((uint8_t*)bw.ptr + o0, w0.data(), w0.size());
        std::memcpy((uint8_t*)bw.ptr + o1, w1.data(), w1.size() * 2);
        std::memcpy((uint8_t*)bw.ptr + o2, w2.data(), w2.size());
        vk::Buffer by0b = ctx.alloc((n0 + n2) * 4);
        vk::Buffer by1b = ctx.alloc(n1 * 4);
        vk::Dispatch d;
        d.barrier = true;
        d.p = &pcat;
        const int m = 3, nrows = n0 + n1 + n2;
        d.grid[0] = (uint32_t)((nrows + 31) / 32); d.tg[0] = 256;
        size_t woffs[6] = {o0, o1, o2, o2, o2, o2};
        for (int j = 0; j < 6; ++j) d.args.push_back(vk::Arg::B(bw, woffs[j]));
        d.args.push_back(vk::Arg::B(bx));
        vk::Buffer* ys[8] = {&by0b, &by1b, &by0b, &by0b, &by0b, &by0b, &by0b, &by0b};
        for (int i = 0; i < 8; ++i) d.args.push_back(vk::Arg::B(*ys[i]));
        d.args.push_back(vk::Arg::V(m));
        d.args.push_back(vk::Arg::V(K));
        d.args.push_back(vk::Arg::V(1));
        d.args.push_back(vk::Arg::V(nrows));
        int sels2[3] = {0, 1, 0}, fns[3] = {0, 2, 0}, ns[3] = {n0, n1, n2}, yfis[3] = {0, 0, n0};
        for (int j = 0; j < 3; ++j) {
            d.args.push_back(vk::Arg::V(0));
            d.args.push_back(vk::Arg::V((sels2[j] << 28) | yfis[j]));
            d.args.push_back(vk::Arg::V((fns[j] << 28) | ns[j]));
            d.args.push_back(vk::Arg::V(0));
        }
        ctx.run({d});
        int bad2 = 0;
        for (int i = 0; i < n0; ++i)
            if (by0b.as<float>()[i] != br0.as<float>()[i] && ++bad2 < 8)
                std::fprintf(stderr, "off sec0[%d]: got %g want %g\n", i, by0b.as<float>()[i], br0.as<float>()[i]);
        for (int i = 0; i < n1; ++i)
            if (by1b.as<float>()[i] != br1.as<float>()[i] && ++bad2 < 8)
                std::fprintf(stderr, "off sec1[%d]: got %g want %g\n", i, by1b.as<float>()[i], br1.as<float>()[i]);
        for (int i = 0; i < n2; ++i)
            if (by0b.as<float>()[n0 + i] != br2.as<float>()[i] && ++bad2 < 8)
                std::fprintf(stderr, "off sec2[%d]: got %g want %g\n", i, by0b.as<float>()[n0 + i], br2.as<float>()[i]);
        if (bad2) { std::fprintf(stderr, "FAIL(offset): %d\n", bad2); return 1; }
        std::fprintf(stderr, "PASS(offset)\n");
    }
    return 0;
}
