# RTX 3090: k_hc_up_mix_n W8 trot-build sharing (+1.5% pooled) and TROT_G (neutral)

Date: 2026-12-18. Host: jarvis-ml, NVIDIA RTX 3090 (sm_86, 24 GB).
Engine: `build-q4l/strata-q4-lite` @ wB1/ampere-verify head (packed-S8 tree),
`Q4LITE_BW_Q4=ON`, `Q4LITE_CUDA_ARCH=86`. Run env both experiments:
`STRATA_BW_Q4=1 STRATA_BW_Q4_EXACT=1 STRATA_Q4_PACK_S8=1
STRATA_Q4_PACK_PARTIAL=1`, `--tree 16 --draft-model qwen4-dflash2-q4.pack
--draft-conf 0.35`, `--vram-reserve-mib 6000`, 12 prompts x 48 tokens.
12/12 IDENTICAL in every leg of every run.

## STRATA_Q4_HC_UPMIX_W8 (packed k_hc_up_mix_n)

The packed `k_hc_up_mix_n<NT>` kernel built its shared `trot` table on warps
0-1 only (2 warps x NT tokens x 2 halves). `STRATA_Q4_HC_UPMIX_W8=1` spreads
the same (tk, half) items over all 8 warps (`task = warp; task < 2*NT;
task += 8`). Per-element math is unchanged (silu -> fwht128_warp -> store),
so output is bit-identical; only the build latency distribution changes.

Two flock-serialized palindromic ABBAs, same binary, env-gated:

| run | order | off legs tok/s | w8 legs tok/s | delta |
|---|---|---|---|---|
| upmixw8n | off,w,w,off | 67.36 / 66.64 | 68.21 / 68.57 | +2.07% |
| upmixw8n2 | w,off,off,w | 66.72 / 67.39 | 67.70 / 67.66 | +0.93% |
| pooled | | 67.03 | 68.04 | **+1.5%** |

Every w8 leg beat every off leg across both runs (min w8 67.66 > max off
67.39), but the magnitude is at the edge of run-to-run drift (~1% between
ABBs). Verdict: small consistent positive; flag stays opt-in pending a
larger-N or longer-run confirmation.

## STRATA_Q4_HC_TROT_G (global trot)

Env-gated global trot broadcast (commit de9f6bcfb). ABBA off,tg,tg,off:

off 67.23 / 66.65 (mean 66.94); tg 67.39 / 66.88 (mean 67.14) -> +0.19%,
inside noise. NEUTRAL; the flag remains env-gated off. (An earlier packed-S8
era run of the same flag showed a regression; this packed-build retest
confirms no win either way.)
