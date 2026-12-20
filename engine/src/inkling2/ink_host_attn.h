// ink_host_attn.h - host-side decode attention over the mapped-RAM KV tier (STRATA_INK_HOST_ATTN=1).
//
// When a global visit's KV spills past dev_cap into mapped pinned host RAM, the GPU attention kernel reads
// it over PCIe.  A single decode token touches every byte of the tier, so that pass is pure bandwidth:
// system RAM on a desktop CPU reads several times faster than the GPU can pull the same pinned pages
// (mikan-919/octoling measures ~45 GB/s RAM vs ~14 GB/s PCIe on an RTX 5060 Ti box and computes its
// RAM-resident attention on the CPU for exactly that reason - MIT, src/gpu/host_attn.rs).  This path scores
// the [dev_cap, end) portion of a global visit's decode attention on host threads and hands the GPU one
// extra partial per KV head to fold into the running online-softmax accumulators.
//
// The score arithmetic replicates k_ink_flash_gqa_splitk_range's SASS: a 128-dim dot as one
// FMUL + three FFMA per 4-wide lane partial, folded by the kernel's xor-butterfly allreduce
// (shfl offsets 16,8,4,2,1), then sc = fmaf(dot, 1/sqrt(128), rel_table[dist]) with
// dist = clamp(qp - pos, 0, 1024).  That makes every score bit-identical to the GPU kernel's.
// The softmax weights cannot be: __expf lowers to MUFU.EX2 (a hardware approximation the host
// cannot reproduce), so ha_expf mirrors its shape - exp2f(x * log2e) - and stays within the
// documented ~2 ulp of MUFU.EX2.  One octoling rule travels with it: a position whose weight is
// below e^-30 of the running max adds less than f32 rounding to the softmax sum, so its V row is
// never read.  The flag is opt-in and the default path is unchanged.
//
// Pure host code (no CUDA): tests/core/ink_host_attn_test.cpp runs it without a GPU.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "strata/kernels/f16_bits.hpp"

namespace ink2 {

constexpr int   kHaHeads     = 24;
constexpr int   kHaKvHeads   = 8;
constexpr int   kHaDim       = 128;
constexpr int   kHaRelExtent = 1024;
constexpr float kHaScale     = 0.08838834613561630249f;  // 1/sqrt(128), f32 bits as compiled into the kernel (0x3DB504F3)
constexpr float kHaLog2E     = 1.4426950216293334961f;   // log2(e), f32 bits the device __expf multiplies by (0x3FB8AA3B)
constexpr float kHaPrune     = 30.0f;                    // skip the V read below e^-30 relative weight

/// Host mirror of device __expf(x): MUFU.EX2 on the sm_120a path computes ex2(x * log2e) with a
/// hardware polynomial (~2 ulp); exp2f on the host rounds the same argument differently.  Scores
/// are bit-identical to the kernel's; weights differ by at most the MUFU approximation error.
inline float ha_expf(float x) { return std::exp2f(x * kHaLog2E); }

/// The kernel's 128-dim dot: each of 32 lanes chains q[lane*4+d]*k[lane*4+d] as FMUL + 3xFFMA,
/// then every lane allreduces with shfl_xor offsets 16,8,4,2,1 (all lanes converge to one value).
/// Replicating that tree makes the host dot bit-identical to the GPU's.
inline float ha_dot_warp(const float* q, const float* krow) {
    float p[32];
    for (int i = 0; i < 32; ++i) {
        const int d = i * 4;
        float t = q[d] * krow[d];
        t = std::fmaf(q[d + 1], krow[d + 1], t);
        t = std::fmaf(q[d + 2], krow[d + 2], t);
        p[i] = std::fmaf(q[d + 3], krow[d + 3], t);
    }
    for (int o = 16; o >= 1; o >>= 1) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = p[i] + p[i ^ o];  // lockstep: lanes read pre-update values
        std::memcpy(p, nxt, sizeof(p));
    }
    return p[0];
}

/// One (m, kv-head) unit: the kv head's three query heads over host positions [p0, p1).
/// `kb`/`vb` point at this kv head's K/V row for position `p0` inside the visit's host tier:
/// row stride between consecutive positions is `row_el` elements (kHaKvHeads * kHaDim).
/// `q3`/`rt3` point at query heads h0 = 3*kh..h0+2.  Writes (m, l, o[128]) per head to *pm/pl/po.
inline void ink_host_attn_kvhead_f16(const uint16_t* kb, const uint16_t* vb, size_t row_el,
                                     const float* q3, const float* rt3, int qp, int p0, int p1,
                                     float* pm, float* pl, float* po, size_t head_stride_el,
                                     size_t* v_reads = nullptr) {
    float mw[3] = {-1e30f, -1e30f, -1e30f};
    float lw[3] = {0.0f, 0.0f, 0.0f};
    std::vector<float> abuf(3 * kHaDim, 0.0f);
    float* a[3] = {abuf.data(), abuf.data() + kHaDim, abuf.data() + 2 * kHaDim};
    float krow[kHaDim];
    size_t nvr = 0;
    for (int p = p0; p < p1; ++p) {
        const uint16_t* kr = kb + (size_t)(p - p0) * row_el;
        for (int d = 0; d < kHaDim; ++d) krow[d] = strata::kernels::f32_from_f16(kr[d]);
        const int dist = std::min(std::max(qp - p, 0), kHaRelExtent);
        float sc[3];
        bool need_v = false;
        for (int r = 0; r < 3; ++r) {
            const float dot = ha_dot_warp(q3 + r * kHaDim, krow);
            sc[r] = std::fmaf(dot, kHaScale, rt3[r * (kHaRelExtent + 1) + dist]);  // FFMA, as in SASS
            need_v |= sc[r] >= mw[r] - kHaPrune;
        }
        if (!need_v) continue;                                   // all three heads prune this position's V row
        ++nvr;
        const uint16_t* vr = vb + (size_t)(p - p0) * row_el;
        for (int r = 0; r < 3; ++r) {
            if (sc[r] < mw[r] - kHaPrune) continue;              // this head prunes: below f32 rounding
            const float mn = std::max(mw[r], sc[r]);
            const float al = (lw[r] > 0.0f) ? ha_expf(mw[r] - mn) : 0.0f;
            const float pw = ha_expf(sc[r] - mn);
            lw[r] = std::fmaf(lw[r], al, pw);
            for (int d = 0; d < kHaDim; ++d)
                a[r][d] = std::fmaf(pw, strata::kernels::f32_from_f16(vr[d]), a[r][d] * al);
            mw[r] = mn;
        }
    }
    for (int r = 0; r < 3; ++r) {
        pm[r * head_stride_el] = mw[r];
        pl[r * head_stride_el] = lw[r];
        std::memcpy(po + r * head_stride_el * kHaDim, a[r], kHaDim * sizeof(float));
    }
    if (v_reads) *v_reads = nvr;
}

/// All M x kHaKvHeads (query, kv-head) units of one visit's host tier.  part_m/part_l/part_o use the
/// [M][kHaHeads][kHaKvHeads(,kHaDim)] split layout with split index == kv head, so the caller merges them
/// with the same fold it uses for GPU splits (n_splits = kHaKvHeads).
///   h_k/h_v:     mapped host K/V for the visit, rows [slot][host_pos][kv_head][dim], fp16 bits
///   committed_end / tree_base: for a verify step (tree_base >= 0) the committed range ends at tree_base;
///                otherwise each row m attends up to q_pos[m] + 1
///   Returns the number of (m, kh) units that attended at least one position.
inline int ink_host_attn_f16(const uint16_t* h_k, const uint16_t* h_v,
                             int host_cap, int dev_cap,
                             const float* q, const float* rel_table,
                             const int32_t* slots, int slot0, const int32_t* q_pos,
                             int tree_base, int M, int n_threads,
                             float* part_m, float* part_l, float* part_o,
                             size_t* v_rows_read = nullptr) {
    const size_t npart = (size_t)M * kHaHeads * kHaKvHeads;
    std::memset(part_m, 0, npart * sizeof(float));
    std::memset(part_l, 0, npart * sizeof(float));
    std::memset(part_o, 0, npart * kHaDim * sizeof(float));
    std::atomic<int> touched{0};
    std::atomic<size_t> vread{0};

    const int units = M * kHaKvHeads;
    const int p1_cap = dev_cap + host_cap;
    auto run = [&](int t) {
        for (int u = t; u < units; u += n_threads) {
            const int m = u / kHaKvHeads, kh = u % kHaKvHeads;
            const int sl = slots ? slots[m] : slot0;
            const int qp = q_pos[m];
            const int end = (tree_base >= 0) ? tree_base : (qp + 1);
            const int p0 = dev_cap;
            const int p1 = std::min(end, p1_cap);
            const int h0 = 3 * kh;
            float* pm = part_m + ((size_t)m * kHaHeads + h0) * kHaKvHeads + kh;
            float* pl = part_l + ((size_t)m * kHaHeads + h0) * kHaKvHeads + kh;
            float* po = part_o + (((size_t)m * kHaHeads + h0) * kHaKvHeads + kh) * kHaDim;
            if (p1 <= p0) {
                for (int r = 0; r < 3; ++r) { pm[r * kHaKvHeads] = -1e30f; pl[r * kHaKvHeads] = 0.0f; }
                continue;
            }
            const uint16_t* kb = h_k + ((size_t)sl * host_cap + (p0 - dev_cap)) * (kHaKvHeads * kHaDim) + (size_t)kh * kHaDim;
            const uint16_t* vb = h_v + ((size_t)sl * host_cap + (p0 - dev_cap)) * (kHaKvHeads * kHaDim) + (size_t)kh * kHaDim;
            const float* q3  = q + ((size_t)m * kHaHeads + h0) * kHaDim;
            const float* rt3 = rel_table + ((size_t)m * kHaHeads + h0) * (kHaRelExtent + 1);
            size_t nvr = 0;
            ink_host_attn_kvhead_f16(kb, vb, (size_t)kHaKvHeads * kHaDim, q3, rt3, qp, p0, p1,
                                     pm, pl, po, (size_t)kHaKvHeads, &nvr);
            ++touched;
            vread += nvr;
        }
    };

    const int nt = std::max(1, std::min(n_threads, units));
    if (nt <= 1) {
        run(0);
    } else {
        std::vector<std::thread> ts;
        ts.reserve((size_t)nt - 1);
        for (int t = 1; t < nt; ++t) ts.emplace_back(run, t);
        run(0);
        for (auto& th : ts) th.join();
    }
    if (v_rows_read) *v_rows_read = vread.load();
    return touched.load();
}

}  // namespace ink2
