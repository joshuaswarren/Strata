# 2026-12-08 — Arc Pro B60 (BMG G21): strata-inkling device-lost at first transfer submit

Scaffold `w9d-vulkan-scaffold` @ 5f61da78. Card: Intel Arc Pro B60 (BMG G21), PCIe 0001:05:00.0,
driver xe. Host: 16-inch M1 Max MacBook Pro running Omarchy lab kernel
7.3.0-2-20261110.1-lab-ARCH, Mesa 26.3.0-devel (mesa-aurora 1:26.3.0_devel.20261201, ANV).

## What was attempted

Matched ABBA of the split-K attention min-p gate (`splitk_min_p`: 256 base vs 64 variant,
`engine/src/inkling2/vulkan/ink_vk_runner.h`, `M <= 32 && max_p >= splitk_min_p`) —
decode/prefill on `Inkling-2-Mini-SQ-15.strata`, `--bench --gpu 0 --prompt-len 512 --gen 128`.

## What happened instead (reproducible 2/2, both arms)

Build per repo recipe (`cmake -S engine/src/inkling2 -B build -DCMAKE_BUILD_TYPE=Release
-DSTRATA_ENABLE_VULKAN=ON`), model loads (13.36 GiB), runner inits
(`[ink_vk] runner ready: slots=1 ctx=656 batch=512 ... KV=123.0 MiB`), then the first dispatch
batch dies:

```
strata-vk: transfer submit: VkResult -4     # VK_ERROR_DEVICE_LOST
xe 0001:05:00.0: Tile0: GT0: Timedout job: seqno=742 ... in strata-inkling
xe 0001:05.0: Xe device coredump has been created
```

Same seqno 742 both runs → deterministic in the workload, not flaky.

## Narrowing facts

- Same card, same boot, same hour: llama.cpp `llama-bench` (ANV ICD) ran 30 min clean,
  pp512 + tg128 ×3 — the hang is specific to this workload's submit pattern.
- Runner preflight passed (robust init, spill pool ready 128 MiB cap, KV mapped); the loss
  lands on the first real transfer submit after runner-ready.
- Shader-dir search defect (separate, minor): the default search order picks a stale
  build-tree copy where `ink_sconv4_prefill_commit.comp` compiles to an entry-point-less
  module ("Missing entry point"); pointing `INK_VK_SHADER_DIR` at the source
  `engine/vulkan/shaders/inkling2` gets past init. Worth fixing the order or shipping .spv.

## Receipts (test host 16m1mbp)

- `/home/joshuawarren/scratch/w88-strata-hang-devcoredump.txt` — 10 MB xe devcoredump (seqno 742)
- `/home/joshuawarren/scratch/w88-strata-abba/p1-a.log`, `p1-b.log` — both arms: full init, then the loss
- Both ABBA builds staged (`w88-strata-a` min_p 256, `w88-strata-b` min_p 64) with
  `/tmp/w88-strata-abba.sh` — the matched A/B runs the moment the hang clears.

## Next

The split-K min-p speedup A/B is blocked on this hang. Candidate angles for whoever picks it
up: the first-batch submit path in `vk_rt.cpp` (timeline semaphores / sync2 on ANV BMG),
the spill-pool 128 MiB cap on the smallest host-visible heap, or a B60-specific dispatch
shape in one of the inkling2 attention kernels (GuC points at one timed-out seqno, so one
dispatch never retires).
