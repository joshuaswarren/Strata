# RTX 3090: k_hc_nd rot[] dedup via k_hc_rot1 — NEUTRAL on dflash2, +4% plain

Date: 2026-12-18. Host: jarvis-ml, NVIDIA RTX 3090 (sm_86, 24 GB).
Engine: `build-q4l/strata-q4-lite` @ wB1/ampere-verify, `Q4LITE_BW_Q4=ON`,
`Q4LITE_CUDA_ARCH=86`. Run env: `STRATA_BW_Q4=1 STRATA_BW_Q4_EXACT=1
STRATA_Q4_PACK_S8=1 STRATA_Q4_PACK_PARTIAL=1`, `--tree 16
--draft-model qwen4-dflash2-q4.pack --draft-conf 0.35`,
`--vram-reserve-mib 6000`, 12 prompts x 48 tokens. 12/12 IDENTICAL every leg.

## Change (env-gated `STRATA_Q4_HC_ROT1=1`, default off)

`k_hc_nd` (the fused N==1 hc read, ~260 blocks x 128 threads) recomputed the
same 8192-float `rot[]` (group RMS + FWHT-128 of h*norm_w) and the four group
rstd values in EVERY block — the inputs depend only on h/norm_w/eps. The flag
splits that work into `k_hc_rot1` (one block, identical instruction sequence
-> bit-identical rot/rstd) which publishes rot[] + rstd[4] to global; each
`k_hc_nd` block then reads rot[] from L2 instead of recomputing, and skips
its own rstd write. The 32 KiB shared `rot[]` stays allocated (unused in
rot1 mode), so occupancy is unchanged — only the redundant compute is removed.

## Warm interleaved ABBA (off, r, r, off; flock-serialized)

| leg | plain tok/s | dflash2 N=16 tok/s |
|---|---:|---:|
| off1 | 101.06 | 67.12 |
| r1   | 104.61 | 67.37 |
| r2   | 103.84 | 67.15 |
| off2 |  99.17 | 66.88 |
| pooled off | 100.12 | 67.00 |
| pooled rot1 | 104.23 | 67.26 (+0.4%) |

- dflash2: +0.4%, inside run-to-run drift -> NEUTRAL for the verify path.
  The N==1 hc read is a small share of a verify round; the rot recompute was
  already hidden under the weight loads / other kernels.
- plain decode (N==1 every step): +4.1% pooled — the dedup does pay where
  k_hc_nd is the whole step, but that path is not the dflash2 bottleneck.
- Bit-exactness held: 12/12 IDENTICAL in all four legs (rot1 and in-block
  arithmetic are the same instruction sequence by construction).

Verdict: keep env-gated off for dflash2; revisit only if plain decode or a
smem-free variant (drop the 32 KiB shared rot in rot1 mode) becomes the
target. The smem-free variant is the obvious next iteration — occupancy is
the remaining lever.
