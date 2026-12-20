# RTX 3090: HC rotation / trot-swizzle / dflash2-head opt-in flags — correctness clean, perf within noise

Date: 2026-12-19/20. Host: jarvis-ml, NVIDIA RTX 3090 (sm_86, 24 GB).
Engine: `build-q4l-u4/strata-q4-lite` (wB1 kernel work, uncommitted at
`engine/src/q4lite/q4_hc.cu` + `q4_dflash2_bw.cu`). All flags opt-in env
gates, default off. 12 prompts x tokens, temp 0, `IDENTICAL` per prompt in
every leg.

## STRATA_Q4_HC_TROT_SWZ (bench 2026-12-19, `trotswz/`)

Swizzled trot index `((ii<<5)|(ii>>3))&255` in the `k_hc_nd` /
`k_hc_up_mix` template paths (`NT, SWZ` instantiations). dflash2 N=16 path,
flock-serialized off/on x3:

| arm | plain tok/s | dflash2 N=16 tok/s |
|---|---:|---:|
| off | 108.59 / 115.64 / 116.76 (med 115.64) | 78.61 / 82.34 / 82.61 (med 82.34) |
| on  | 114.27 / 116.39 / 113.36 (med 114.27) | 80.67 / 81.99 / 81.92 (med 81.92) |

Delta: plain -1.2%, dflash2 -0.5% — inside run-to-run noise. 12/12
IDENTICAL in all six legs.

## STRATA_Q4_HC_ROT_G (bench 2026-12-20, `out-rotg-20261220T000522Z/`)

`k_hc_nd` recomputes the group RMS + FWHT-128 rotation instead of reading
the hoisted copy; aimed at the hc kernel's 2.1 ms/round busy share. MTP
spec K=2, `--gen 192`, interleaved off/on x3, same binary:

| arm | plain tok/s | spec K=2 tok/s | acceptance |
|---|---:|---:|---|
| off | 87.69 / 81.00 / 87.86 (med 87.69) | 129.51 / 119.99 / 130.26 (med 129.51) | 0.803 / 0.641 |
| on  | 92.41 / 86.15 / 86.51 (med 86.51) | 137.55 / 129.17 / 132.56 (med 132.56) | 0.803 / 0.641 |

Delta: plain -1.3%, spec +2.4%. The off2 leg (81.00 plain / 119.99 spec)
was a slow outlier; medians move less than leg spread. Per-prompt
fingerprints (`fp-*.txt`) are byte-identical across arms (md5
e60bedf69d38ce22882700df79b0f8c9 x6), 12/12 IDENTICAL, acceptance
identical — the recompute is bit-exact as designed.

## STRATA_Q4_DF2_HEAD_S8 (bench 2026-12-20 04:15-04:20Z, `out-df2head-20261220T041534Z/`)

`q4_dflash2_bw.cu`: the vocab head (V=248320) always exceeds
`bw_verify_dense`'s row cap, so every dflash2 verify round takes the
fallback; with the flag the packed ep-form `gemv_s8_split` (aligned loads)
replaces the generic S_K file-form GEMV. ABBA off/on x3, dflash2
`--tree 16 --draft-conf 0.35`, PACK_S8+PACK_PARTIAL held constant,
`qwen4-dflash2-q4.pack` drafter, 12 prompts x 48 tokens:

| arm | plain tok/s | dflash2 N=16 tok/s |
|---|---:|---:|
| off | 138.08 / 137.68 / 137.21 (med 137.68) | 91.39 / 91.85 / 90.93 (med 91.39) |
| on  | 135.04 / 137.98 / 137.15 (med 137.15) | 90.88 / 91.40 / 91.31 (med 91.31) |

Delta: plain -0.4%, dflash2 -0.09% — dead neutral. Deterministic
fingerprint (per-prompt rounds / tok-per-round / max_acc) is identical
across all six legs (md5 cd3d04dba53a671e4b3f9da93e0d2f87), 12/12
IDENTICAL everywhere: the ep-form head GEMV is bit-exact but buys
nothing measurable — the head is not the round's bottleneck at this
shape.

## #14198 Strata-vs-Betelgeuse ABBA (2026-12-19, `out-abba-20261219T222528Z/`)

Strata leg completed: spec K=2 124.78 tok/s (x1.63 vs plain 76.5).
Betelgeuse `bel-server` leg failed its health check and never served —
the matched comparison is incomplete and needs a rerun when the GPU is
free.

## Status

Correctness: clean everywhere measured — all three flags produce
bit-identical output. Performance: every delta is within noise
(TROT_SWZ -0.5%/-1.2%, ROT_G +2.4% spec / -1.3% plain, DF2_HEAD_S8
-0.09%/-0.4%). No flag shows a defensible win; the keep/drop call is a
code-cleanliness decision, not a perf one. Code stays uncommitted.
