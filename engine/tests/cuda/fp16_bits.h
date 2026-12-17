#pragma once

// Host-side fp16 bit helpers for plain-C++ test TUs: __half_as_ushort /
// __ushort_as_half are __CUDACC__-only in CUDA 12.0's cuda_fp16.h, so tests
// compiled as host code go through the __half struct's bytes instead.
#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>

static inline uint16_t f16_bits_of(const __half h) {
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

static inline __half f16_from_bits(const uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return h;
}
