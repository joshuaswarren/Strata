// ink_host_attn.h - host-side decode attention over the mapped-RAM KV tier (STRATA_INK_HOST_ATTN=1):
// the (m,l,o) partials it writes match a plain scalar reference for the same committed range, the
// e^-30 prune provably skips V reads, and slots/tree_base/threading shape the range the way the GPU
// kernel would shape it.  No GPU needed - the header is pure host code.
#include "ink_host_attn.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using ink2::kHaHeads;
using ink2::kHaKvHeads;
using ink2::kHaDim;
using ink2::kHaRelExtent;
using ink2::kHaScale;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

// Deterministic tiny RNG (same shape as the Rust side's splitmix-ish lcg).
uint64_t rng_state = 88172645463325252ull;
float frand(float scale) {
    rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
    return ((rng_state >> 33) & 0xFFFFFF) / 8388608.0f * scale - scale;
}

// The fixture: two slots, host_cap positions each of [8 kv heads][128 dims] fp16 K and V.
struct Fixture {
    int slots_n  = 2;
    int host_cap = 0;
    int dev_cap  = 64;
    std::vector<uint16_t> k, v;           // [slot][pos][kh][dim]

    void alloc(int cap) {
        host_cap = cap;
        k.resize((size_t)slots_n * cap * kHaKvHeads * kHaDim);
        v.resize(k.size());
    }
    uint16_t* krow(int sl, int p, int kh) { return k.data() + ((size_t)sl * host_cap + p) * kHaKvHeads * kHaDim + (size_t)kh * kHaDim; }
    const uint16_t* krow(int sl, int p, int kh) const { return k.data() + ((size_t)sl * host_cap + p) * kHaKvHeads * kHaDim + (size_t)kh * kHaDim; }
    uint16_t* vrow(int sl, int p, int kh) { return v.data() + ((size_t)sl * host_cap + p) * kHaKvHeads * kHaDim + (size_t)kh * kHaDim; }
    const uint16_t* vrow(int sl, int p, int kh) const { return v.data() + ((size_t)sl * host_cap + p) * kHaKvHeads * kHaDim + (size_t)kh * kHaDim; }
};

void fill_random(Fixture& f) {
    for (auto& x : f.k) x = f16_from_f32(frand(0.5f));
    for (auto& x : f.v) x = f16_from_f32(frand(1.0f));
}

// The scalar reference for one query head over the same range: ordinary softmax, no prune.
void reference_head(const Fixture& f, int sl, int kh, const float* q, const float* rt,
                    int p0, int p1, int qp, float* out /*128*/) {
    double m = -1e30, l = 0.0;
    std::vector<double> acc(kHaDim, 0.0);
    for (int p = p0; p < p1; ++p) {
        const uint16_t* kr = f.krow(sl, p, kh);
        double s = 0.0;
        for (int d = 0; d < kHaDim; ++d) s += (double)q[d] * f32_from_f16(kr[d]);
        const int dist = std::min(std::max(qp - p, 0), kHaRelExtent);
        s = s * kHaScale + rt[dist];
        const double mn = std::max(m, s);
        const double al = l * std::exp(m - mn);
        const double pw = std::exp(s - mn);
        l = l * std::exp(m - mn) + pw;
        for (int d = 0; d < kHaDim; ++d) acc[d] = acc[d] * al + pw * f32_from_f16(f.vrow(sl, p, kh)[d]);
        m = mn;
    }
    for (int d = 0; d < kHaDim; ++d) out[d] = (float)(l > 0 ? acc[d] / l : 0.0);
}

// Fold one head's host partials the way k_ink_flash_gqa_fold_splits does (l<=0 splits skipped).
void fold_head(const float* pm, const float* pl, const float* po, int splits, float* out /*128*/, float* l_out) {
    float mg = -1e30f;
    for (int s = 0; s < splits; ++s) if (pl[s] > 0.0f && pm[s] > mg) mg = pm[s];
    float lt = 0.0f;
    std::memset(out, 0, kHaDim * sizeof(float));
    for (int s = 0; s < splits; ++s) {
        if (pl[s] <= 0.0f) continue;
        const float w = std::exp(pm[s] - mg);
        lt += pl[s] * w;
        for (int d = 0; d < kHaDim; ++d) out[d] += po[s * kHaDim + d] * w;
    }
    if (lt > 0.0f) for (int d = 0; d < kHaDim; ++d) out[d] /= lt;
    *l_out = lt;
}

bool close(float a, float b, float tol) { return std::fabs(a - b) <= tol * std::max(1.0f, std::fabs(b)); }

// Run one (m, slot, qp) against random data; compare every query head's folded output to the reference.
void check_range(int M, int dev_cap, int host_cap, const int* sls, int slot0,
                 const int* qpos, int tree_base, int p0_ref, const int* p1_ref, int threads) {
    Fixture f;
    f.dev_cap = dev_cap;
    f.alloc(host_cap);
    fill_random(f);

    std::vector<float> q((size_t)M * kHaHeads * kHaDim);
    std::vector<float> rt((size_t)M * kHaHeads * (kHaRelExtent + 1));
    for (auto& x : q)  x = frand(1.0f);
    for (auto& x : rt) x = frand(0.4f);

    std::vector<float> pm((size_t)M * kHaHeads * kHaKvHeads);
    std::vector<float> pl(pm.size());
    std::vector<float> po(pm.size() * kHaDim);
    ink2::ink_host_attn_f16(f.k.data(), f.v.data(), host_cap, dev_cap,
                            q.data(), rt.data(), sls, slot0, qpos, tree_base, M, threads,
                            pm.data(), pl.data(), po.data());

    for (int m = 0; m < M; ++m) {
        const int sl = sls ? sls[m] : slot0;
        const int qp = qpos[m];
        for (int kh = 0; kh < kHaKvHeads; ++kh) {
            for (int r = 0; r < 3; ++r) {
                const int h = 3 * kh + r;
                const float* pmh = pm.data() + ((size_t)m * kHaHeads + h) * kHaKvHeads;
                const float* plh = pl.data() + ((size_t)m * kHaHeads + h) * kHaKvHeads;
                const float* poh = po.data() + ((size_t)m * kHaHeads + h) * kHaKvHeads * kHaDim;
                // the host path writes exactly one partial per head, at split index == kh
                for (int s = 0; s < kHaKvHeads; ++s)
                    if (s != kh) { CHECK(plh[s] == 0.0f); }
                float got[kHaDim], l;
                fold_head(pmh, plh, poh, kHaKvHeads, got, &l);
                const int p1 = std::min(p1_ref[m], dev_cap + host_cap);
                if (p1 <= p0_ref) { CHECK(l == 0.0f); continue; }
                std::vector<float> want(kHaDim);
                reference_head(f, sl, kh, q.data() + ((size_t)m * kHaHeads + h) * kHaDim,
                               rt.data() + ((size_t)m * kHaHeads + h) * (kHaRelExtent + 1),
                               p0_ref, p1, qp, want.data());
                for (int d = 0; d < kHaDim; ++d) CHECK(close(got[d], want[d], 1e-4f));
            }
        }
    }
}
}  // namespace

int main() {
    // 1) single slot, M=1, range [dev_cap, qp+1) across the whole host tier
    {
        int qpos[1] = { 64 + 3000 };
        int p1[1]   = { qpos[0] + 1 };
        check_range(1, 64, 4096, nullptr, 0, qpos, -1, 64, p1, 4);
    }
    // 2) two slots via the slots array (mode-1 shape), different qp per row
    {
        int sls[2]  = { 1, 0 };
        int qpos[2] = { 64 + 700, 64 + 1500 };
        int p1[2]   = { qpos[0] + 1, qpos[1] + 1 };
        check_range(2, 64, 2048, sls, 0, qpos, -1, 64, p1, 3);
    }
    // 3) tree_base clamps the committed end (verify-step shape)
    {
        int qpos[1] = { 64 + 900 };
        int p1[1]   = { 64 + 500 };           // tree_base - committed range ends early
        check_range(1, 64, 2048, nullptr, 0, qpos, 64 + 500, 64, p1, 2);
    }
    // 4) committed end inside dev_cap -> the host tier is untouched, every l stays 0
    {
        int qpos[1] = { 30 };
        int p1[1]   = { 31 };
        check_range(1, 64, 2048, nullptr, 0, qpos, -1, 64, p1, 2);
    }
    // 5) a dominant K row prunes the V reads of everything after it - observable through v_rows_read
    {
        Fixture f;
        f.alloc(4096);
        fill_random(f);
        int qpos[1] = { 64 + 4000 };
        // align q head 0 and a chosen K row to the same vector: dot becomes huge vs the noise
        std::vector<float> q((size_t)kHaHeads * kHaDim, 0.0f);
        std::vector<float> rt((size_t)kHaHeads * (kHaRelExtent + 1), 0.0f);
        const int hot = 64 + 8;             // host-tier position index of the dominant key
        for (int d = 0; d < kHaDim; ++d) {
            f.krow(0, hot - 64, 0)[d] = f16_from_f32(2.0f);
            q[0 * kHaDim + d] = 4.0f;       // all three query heads of kv head 0 share the hot key -
            q[1 * kHaDim + d] = 4.0f;       // a position's V row is skipped only when every head prunes it
            q[2 * kHaDim + d] = 4.0f;
        }
        std::vector<float> pm((size_t)kHaHeads * kHaKvHeads);
        std::vector<float> pl(pm.size());
        std::vector<float> po(pm.size() * kHaDim);
        size_t vrows = 0;
        ink2::ink_host_attn_f16(f.k.data(), f.v.data(), f.host_cap, 64,
                                q.data(), rt.data(), nullptr, 0, qpos, -1, 1, 1,
                                pm.data(), pl.data(), po.data(), &vrows);
        // unpruned total = M x 8 kv heads x positions; the dominant key prunes most of kv head 0's
        const size_t total = (size_t)kHaKvHeads * (qpos[0] + 1 - 64);
        CHECK(vrows > 0 && vrows < total);
    }
    // 6) thread count does not change the partials
    {
        Fixture f;
        f.alloc(1024);
        fill_random(f);
        int qpos[1] = { 64 + 900 };
        std::vector<float> q((size_t)kHaHeads * kHaDim);
        std::vector<float> rt((size_t)kHaHeads * (kHaRelExtent + 1));
        for (auto& x : q)  x = frand(1.0f);
        for (auto& x : rt) x = frand(0.4f);
        std::vector<float> pm1((size_t)kHaHeads * kHaKvHeads), pl1(pm1.size()), po1(pm1.size() * kHaDim);
        std::vector<float> pm8(pm1.size()), pl8(pm1.size()), po8(po1.size());
        ink2::ink_host_attn_f16(f.k.data(), f.v.data(), f.host_cap, 64, q.data(), rt.data(),
                                nullptr, 0, qpos, -1, 1, 1, pm1.data(), pl1.data(), po1.data());
        ink2::ink_host_attn_f16(f.k.data(), f.v.data(), f.host_cap, 64, q.data(), rt.data(),
                                nullptr, 0, qpos, -1, 1, 8, pm8.data(), pl8.data(), po8.data());
        CHECK(std::memcmp(pm1.data(), pm8.data(), pm1.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(pl1.data(), pl8.data(), pl1.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(po1.data(), po8.data(), po1.size() * sizeof(float)) == 0);
    }
    if (failed) { std::fprintf(stderr, "%d checks failed\n", failed); return 1; }
    std::printf("ink_host_attn_test OK\n");
    return 0;
}
