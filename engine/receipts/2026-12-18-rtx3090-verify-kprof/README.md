# RTX 3090 tree-16 EXACT verify: per-kernel attribution (CUPTI kprof)

Date: 2026-12-18. Host: jarvis-ml, NVIDIA RTX 3090 (sm_86, 24 GB).
Engine: `build-q4l/strata-q4-lite` @ `919e802e` + wB1 Ampere-verify patches
(`STRATA_Q4_GEMV_KRB`, `STRATA_Q4_HC_SPLIT2_RB2`), `Q4LITE_BW_Q4=ON`,
`Q4LITE_CUDA_ARCH=86`. Run: `STRATA_BW_Q4=1 STRATA_BW_Q4_EXACT=1`,
`--tree 16 --draft-model qwen4-dflash2-q4.pack --draft-conf 0.35`,
12 prompts x 96 tokens (`prompts12.txt`). Result: 12/12 IDENTICAL.

## Method

- CUPTI tracer `libkprof.so` (w86's `cupti_kprof.cpp`), `KPROF_GATE` opened after
  model load; `trace.tsv` = 248,768 events, CUPTI window 4,152.6 ms,
  224,842 kernels, kernel-busy 3,367.8 ms (~81% of window).
- Traced decode: 62.19 tok/s dflash2 vs ~70 untraced (~11% launch overhead);
  per-round wall ~53 ms traced vs ~35 ms untraced. Kernel *durations* are
  GPU-side and unaffected by launch gaps.
- Round segmentation: dflash2 draft kernels (`dflash2_cu`, `q4_dflash2_bw_cu`)
  cluster into 553 draft bursts; inter-burst windows containing tree-verify-
  exclusive kernels (`*_tree`, `split2f_n`, `tc8_dense`, `attn_chunk`, `qsa_*`,
  `df2_*`) = 79 verify rounds; the other 78 windows = plain decode (excluded).

## Per-verify-round kernel busy (79 rounds, traced durations)

| family | ms/round | share | top kernels (ms/round, launches/round, avg us) |
|---|---:|---:|---|
| moe (routed+shared+ling32) | 21.42 | 54% | k_gemv<0> 12.6ms/88x, k_gemv<1> 8.3ms/88x, k_grouped ~2.6ms/2x, gemv_sk<8,8> 1.88ms/1x |
| dense gemv (s8 file/packed) | 9.08 | 23% | k_s8_nt<2,8,2,f> 4.71ms/99x 47.5us, k_s8f_split<2,8> 1.39, k_s8_nt<4,8,2,f> 1.31, k_s8f_split<4,8> 0.83, k_s8_nt<1,8,2,f> 0.46 |
| hc elementwise | 6.63 | 17% | k_hc_up_mix_fn<8> 2.52ms/78x 32.3us, k_s8_split2f_n<8> 1.38ms/78x, k_hc_norm_rot 1.01ms/178x, k_hc_up_mix_f 0.69, k_s8_split2f 0.63 |
| gdn | 1.24 | 3% | k_bw_gdn_step_split_tree 0.46ms/29x, step_split+commit 0.38, out_norm 0.11, gates 0.10, conv_l2_tree 0.08 |
| attn | 0.97 | 2.5% | attn_chunk_kernel 0.36ms/22x 16.7us, norm_rope 0.13, block_scores 0.13, merge_v2 0.06 |
| glue/other | 0.67 | 2% | hc_inject 0.26, ple_*, argmax_par |

Verify-round kernel busy total ~39.3 ms/round traced (rest = launch gaps).

## Findings

1. **The hot dense GEMV is the NT=8 file-form path, not NT=16.**
   `k_s8_nt<2,8,2,true>` (WPR=2, NT=8, RB=2, FILE) = 4.71 ms/round, 99
   launches/round (~2.5/layer), 47.5 us avg — the single largest wB1-owned
   kernel. `d_gemv_nmax()=16` under window verify, but hc/gdn/attn projections
   arrive as N=8 calls. The NT=16 instantiation (`<2,16,4>`) runs only ~1.3x/round.
2. **STRATA_Q4_GEMV_KRB measured NEUTRAL.** ABBA (5 legs, prompts12, all
   12/12 IDENTICAL): pooled dflash2 KRB4={69.20,72.23} KRB2={70.31,71.03}
   KRB1={66.49} tok/s. RB 4->2 buys occupancy but the kernel is
   bandwidth/latency-bound on 262B file-form superblocks; acc[] register
   pressure was not the limiter. RB=1 is ~7% worse. Env gate retained
   (default = previous behaviour per-NT), no default flip.
3. **hc elementwise is the second wB1 target.** `k_hc_up_mix_fn<8>` is a
   per-row file-form S8 GEMV fused with sigmoid gating: 2.52 ms/round at
   32.3 us/launch, grid=D/2, two __syncthreads, K=256 — latency-bound
   (<<1 MB weights/launch). `k_s8_split2f_n<8>` 1.38 ms/round is the down
   projection; `k_s8_split2f_n_rb2` (256-thread, 2 row-groups, REG 96 vs ~128,
   8->16 warps/SM) ABBA pending.
4. **gdn/attn are small.** step_split_tree 0.46 + conv/out_norm/gates ~0.8
   ms/round total; attn_chunk 0.36 ms/round. Even a 2x win here is <1.5% of
   round — not the path to 2.5x alone.
5. **MoE is 54% of round** (wAX territory: k_gemv expert GEMVs ~21 ms/round).
   The >=2.5x target requires both sides: wAX dense-win_tc + MoE staging AND
   wB1 dense-gemv/hc gains.

## Register census (wAX build objects, same base)

- k_s8_nt<*,16,4,true>: REG=168, SHARED=1024 (acc[4][16]=64 regs)
- k_s8_nt<*,NT,2,true> NT=8: ~100-120 regs (acc[2][8]=16)
- k_s8_split2f_n_rb2<16>: REG=96; <8>: ~62-76
- k_bw_gdn_step_split_tree: SHARED=26624
- attn tree kernels: REG 12-40, many tiny launches

## Next candidates (bit-exact preserving)

- k_s8_nt FILE path: software-pipeline the sb loop (preload next superblock
  while computing current) — same per-(row,token) K-order and combine, pure
  latency hiding. Or WIDE=uint4 code loads.
- k_hc_up_mix_fn: restructure to cut the two __syncthreads / raise rows per
  CTA, or split sigmoid-reduce across warps differently — must preserve the
  fixed part[] combine order.
- gemv_sk_kernel<8,8> (ling32, 1.88 ms/round): identify matrix; likely PLE or
  shared-expert path — check s8f_skip / code!=8 eligibility.

Raw data: `kprof/trace.tsv` (31 MB), `kprof/kprof.json`,
`/tmp/kprof_rounds2.py`, `/tmp/kprof_top.py` on the dev host.

## ABBA verdicts on the env-gated variants (all 12/12 IDENTICAL per leg)

Tree-16 EXACT (`STRATA_BW_Q4=1 STRATA_BW_Q4_EXACT=1`), prompts12, `--gen 96`,
dflash2 pack, warmed interleaved legs under the GPU flock. SUMMARY tok/s is
the dflash2 N=16 arm; decode_s is the pooled per-leg decode seconds.

| variant | legs | dflash2 tok/s | verdict |
|---|---|---|---|
| `STRATA_Q4_GEMV_KRB` RB∈{4,2,1,2,4} | krb4 69.2/72.2, krb2 70.3/71.0, krb1 66.5 | RB2 ≈ RB4 (pooled decode 16.04 vs 15.77 s), RB1 ~7% worse | NEUTRAL — occupancy hypothesis does not pay at these sizes |
| `STRATA_Q4_HC_SPLIT2_RB2` {0,1,0,1} | hc0 73.16/72.96, hc1 72.36/73.05 | ~-0.5% | NEUTRAL |
| `STRATA_Q4_HC_UPMIX_W8` {0,1,0,1} | w80 73.00/71.13, w81 73.69/72.48 | ~+1.4% | MARGINAL — inside run-to-run noise, kept env-gated off by default |

Read: three occupancy/ILP reshapes of the same arithmetic all land within
±1.5%. The dense verify kernels are not waiting on CTA occupancy — ncu
(bound check on `k_s8_nt<2,8,2,true>`, 4.71 ms/round) decides whether the
next lever is memory-level parallelism inside the sb loop or a different
kernel entirely. Logs: `krb-abba/`, `hc-abba/`, `upmix-abba/` on the dev host.

## Follow-up ABBA verdicts (packed build, res=6000, 12/12 IDENTICAL per leg)

| variant | legs (dflash2 tok/s) | pooled | verdict |
|---|---|---|---|
| `STRATA_Q4_HC_DPB` 2 vs 4 | dpb2 76.53/76.76, dpb4 76.45/76.71 | 76.65 vs 76.58 | NEUTRAL — DPB=4 buys nothing over DPB=2 on sm_86 |
| weight-decode hoist in `k_s8_split`/`k_s8_nt` (wf[8]/wf[RB][8] once per sb instead of per token) | old 76.79/75.29, new 76.28/76.02 | 76.04 vs 76.15 (+0.14%) | NEUTRAL — ptxas had already hoisted the int8->float converts; reverted |

SASS census (`cuobjdump -sass`, sm_86): `k_s8_nt<2,8,2,false>` is
compute-bound (432 FFMA vs 48 LDG.128 static), `k_hc_up_mix_n<8>` is
special-function bound (202 CALL + 201 SHFL.BFLY + 46 MUFU.RCP/EX2 for the
per-element sigmoid on lane 0). `k_s8_nt` REG:79 -> 37.5% occupancy;
`k_s8_swiglu2<2,4,16>` REG:108 -> 25%.

## Occupancy + trot ABBA verdicts (same packed env, res=6000, 12/12 IDENTICAL per leg)

| variant | legs (dflash2 tok/s) | verdict |
|---|---|---|
| `__launch_bounds__(128, minBlocks=8)` on `k_s8_nt`/`k_s8_swiglu2` NT<=8 | old 76.37/83.31, new 51.50/54.28 | **REGRESSION ~-30%** — the 64-reg cap forces STACK:128 spills on the hot `k_s8_nt<2,8,2>`; compute/issue-bound, not occupancy-bound. Reverted. |
| `STRATA_Q4_HC_TROT_G` (trot silu+fwht hoisted to one `k_hc_trot` launch + global->shared stage) | off 54.56/54.39, tg 54.16/54.20 | NEUTRAL (~+-0.5%, inside noise) — phase-1 trot rebuild was not the bottleneck (consistent with UPMIX_W8 marginal). Kept env-gated off by default. |

Note: the trotg/lbabba legs ran on the launch_bounds binary (~54 tok/s dflash2 floor);
the A/B deltas are internally valid. Post-revert binary restores ~76 tok/s.

## STRATA_BW_Q4_VHEAD ABBA (res=6000, packed env, 12/12 IDENTICAL per leg)

Root cause of the `gemv_sk` draft-head cost (1.57 ms/r): `build_bw_vhead` skipped the
lossless bit-plane lm_head whenever `experts_host > 0` (always true on the elastic 3090
split) and the inner VRAM gate `need + keep_free > free` can never pass because free ~ reserve.
`STRATA_BW_Q4_VHEAD=1` (forced) now also waives keep_free inside `bw_vhead_build`
(q4_model.cu); the ~242 MiB alloc leaves ~5.6 GiB headroom at res=6000.

| arm | legs (dflash2 tok/s) | pooled | plain tok/s |
|---|---|---|---|
| off (full_s8k draft head) | 67.23 / 66.81 | 67.02 | 104.40 / 103.14 |
| `STRATA_BW_Q4_VHEAD=1` (vhead_bp) | 69.33 / 69.98 | 69.66 | 107.40 / 108.00 |

**+3.9% dflash2, +3.4% plain, 12/12 IDENTICAL.** The win is bigger than the draft-head
delta alone: the same bit-plane head also serves the main-model argmax path
(`use_vhead_bp` in q4_engine.cu). Opt-in only; unset env keeps the old skip.
