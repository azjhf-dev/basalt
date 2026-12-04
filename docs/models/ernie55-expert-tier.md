---
id: ernie55-expert-tier
type: doc
aliases: [ernie55-tier]
---
# ERNIE 5.5 expert tier: the placement plan

The Preview's routed experts are ~137 GiB of MXFP4 blobs (42 MoE layers x 512 experts of ~6.37 MiB each,
latent = ff = 2048). The 48 GB two-card target cannot hold them in VRAM, so generation needs the tiered
placement Basalt already runs for deepseek41: some experts home on the main card, some on the second card,
most pinned in RAM, the rest read from the pack file.

`src/models/ernie55/tier.{hpp,cpp}` computes that placement. It is pure and CUDA-free:

- `plan_tier(pack, budget, plan, err)` reads the pack's experts layout (blob size, per-layer offsets, expert
  count) and a byte budget (main VRAM, second-card VRAM, RAM, RAM cap) and produces a per-layer
  `policy::Homes`. The admission and placement rules are deepseek41's own (`tier_policy.hpp`): they are
  architecture-neutral, so the port reuses them rather than re-deriving them.
- `place_of(layer_plan, copies, rank)` says where the expert at a routing rank lives. Ranks are file order
  until a routing-frequency table exists (deepseek41 has the same fallback).
- `describe(plan)` renders the plan for the logs.

All slot counts are per layer and uniform: every MoE layer of the Preview packs the same blob size, so the
budget divides evenly.

## What the 48 GB target looks like

From the host test (`tier_test.cpp`, synthetic Preview-scale pack): with ~16 GiB of expert slots on each
card and a 96 GiB RAM tier, every layer homes 61 experts on the main card, 61 on the second card, 367 in
RAM, and 23 stay in the file (read on miss, computed by the CPU share). RAM size on the target box is not
yet known; the plan takes it as input.

## What this is not (yet)

The CUDA side, promotions/LRU, bus fetches, and the CPU compute share are the deepseek41 `ExpertTier`'s job
and are NOT ported here. One deliberate difference blocks reusing the deepseek41 CPU expert path:
`kernels::cpu::NativeFmt` computes SwiGLU experts, while ERNIE experts are SiTU-activated and latent-side
(rmsnorm + up projection after the down sum, exp-scale weighting), so the CPU share will build on the
existing `situ_moe` CPU fallback instead of `native_gu_rows`.

## Test

```
g++ -std=c++17 -I include -I src src/core/model_file.cpp src/platform/file.cpp \
    src/platform/memory.cpp src/models/ernie55/pack.cpp src/models/ernie55/ref.cpp \
    src/models/ernie55/tier.cpp src/models/ernie55/tier_test.cpp -o /tmp/ernie55_tier_test
/tmp/ernie55_tier_test /tmp/tiny-ernie55.basalt
```

Covers the Preview-scale plan (synthetic pack), the policy edge cases (empty budget, all-main, mostly-file,
copies-only when RAM is roomy) and the converted tiny pack end to end.
