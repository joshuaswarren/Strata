# RTX 3090: partial packed S8_K copies unlock the ep-form dense GEMV (+6.2% dflash2)

Date: 2026-12-18. Host: jarvis-ml, NVIDIA RTX 3090 (sm_86, 24 GB).
Engine: `build-q4l/strata-q4-lite` @ `956c7ba4` (wB1/ampere-verify),
`Q4LITE_BW_Q4=ON`, `Q4LITE_CUDA_ARCH=86`. Run: `STRATA_BW_Q4=1
STRATA_BW_Q4_EXACT=1 STRATA_Q4_PACK_S8=1 STRATA_Q4_PACK_PARTIAL=1`,
`--tree 16 --draft-model qwen4-dflash2-q4.pack --draft-conf 0.35`,
`--vram-reserve-mib 6000`, 12 prompts x 48 tokens. Result: 12/12 IDENTICAL
in every leg.

## Why

`GpuModel::build_packed_s8` was all-or-nothing: when the packed S8_K set did
not fit `freeb - keep_free` it returned without packing anything. On a 24 GB
card with host-resident experts that is the steady state, so every dense
GEMV silently stayed on the file form (`gemv_s8f` / `k_s8f_split` /
`k_hc_up_mix_f`). `STRATA_Q4_PACK_PARTIAL=1` packs mats in list order until
the budget is spent; the rest keep the file-form path. Unset = old behavior.

## Warm interleaved ABBA (off, pk, pk, off; flock-serialized)

| leg | packed S8 | plain tok/s | dflash2 N=16 tok/s | load s |
|---|---|---:|---:|---:|
| off1 | 0.00 GiB | 108.67 | 72.69 | ~29 |
| pk1  | 2.27 GiB | 112.60 | 76.69 | 175.2 |
| pk2  | 2.27 GiB | 113.03 | 76.78 | 21.2 |
| off2 | 0.00 GiB | 108.24 | 71.80 | 0.6 |
| pooled off | | 108.46 | 72.25 | |
| pooled pk  | | 112.82 | **76.74 (+6.2%)** | |

GEMV census (`STRATA_Q4_GEMV_LOG=1`): off legs file-form only; pk legs
`GEMVS=955` packed calls, `GEMVF=0` — every dense GEMV on the ep-form
`k_s8_nt` / `k_s8_split` kernels. The file-form-only kernels
(`k_hc_up_mix_fn`, `gemv_sk` head) no longer appear in the packed trace.

## Warm-load disclosure

Packing is a one-time load cost: the first packed load took 175.2 s vs
~21-29 s unpacked (2.27 GiB `repack_s8` + device allocations). Later loads
under the same budget are unaffected (pk2 21.2 s, page-cache warm). PARTIAL
never exceeds the free-VRAM budget, so resident experts are not crowded out;
`keep_free` and the RDNA4 `r97_extra` reserve are honored per-mat.

## Post-pack per-verify-round kernel busy (CUPTI kprof, 465 rounds)

moe 24.4, dense gemv 12.7, hc 8.1, gdn 1.7, attn 1.3 ms/win (traced).
Top wB1-owned: `k_s8_split<2,8,1>` 4.18 ms/r, `k_s8_nt<2,8,2,Lb0>` 3.51 ms/r
(+ `<4,8,2>` 1.01, `<2,16,4>` 0.79), `k_hc_up_mix_n<8>` 2.18, `k_hc_nd` 2.12,
`k_hc_up_mix_r` 1.06, `k_s8_swiglu2<2,4,16>` 1.31 ms/r.

Raw data: `kprof-packed/trace.tsv` (2.0M events), `packabba2/` logs,
`/tmp/wB1-packabba2.out` on the dev host.
