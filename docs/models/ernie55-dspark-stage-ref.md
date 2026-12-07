---
id: ernie55-dspark-stage-ref
type: doc
aliases: [ernie55-dspark-ref]
---
# ERNIE 5.5 DSpark draft stage: CPU-reference compute

Iteration 14, 2026-12-06. One DSpark draft stage now computes on CPU: `src/models/ernie55/dspark_ref.{hpp,cpp}`
reads the raw drafter bytes through the contract views (`dspark.hpp`) and runs the stage's attention and latent
MoE, cross-checked against an extended numpy oracle (`tools/convert/ernie55_ref_oracle.py`, new `dspark`
section) over the tiny pack.

## What landed

- **Raw safetensors readers** over `dspark/raw`: BF16/F32 vecs and mats, FP8 E4M3 + F32 128x128 scale grids
  (both of the checkpoint's scale-suffix styles), and checkpoint MXFP4 (I8 pairs + E8M0 scales). The MXFP4
  decode uses the doubled E2M1 table with 2^(s-128), matching the repacked experts section's
  `dequantize_mxfp4` exactly. (The oracle's first cut halved the values; SiTU's nonlinearity makes a uniform
  expert scale visible, and the cross-check caught it.)
- **`load_dstage_attn` / `load_dstage_moe`**: a stage's weights, with the VHA postmix folded as the converter
  folds the trunk's (m = I + V U^T) and the dual router stacked [2E, H].
- **`dstage_attn`**: the compressor-free HCA block (the draft block is 7 tokens, far inside the window):
  low-rank query + per-head norm, roped q and kv at the block's positions, causal sliding-window attention
  with sinks, VHA postmix, gated o-projection. Mirrors the trunk HCA minus the compressor.
- **`dstage_moe`**: the trunk latent-MoE formula (dual sigmoid router, correction-bias selection, exp-scale
  weighting, latent down/norm/up, SiTU experts, shared expert on x) with experts decoded from the stage's raw
  MXFP4 slices.

## Verification

`ernie55_dspark_ref_test` runs both paths on the oracle's own inputs (7-token attention block, 6 MoE tokens,
stage 0 of the tiny pack): max rel |diff| (|d-e|/(1+|e|)) is 2.08e-05 attention, 5.28e-05 MoE, under the same
tolerances as the trunk suites. Full regression green: pack/ref/contract/kernel/MLA/hc-moe/dspark suites,
7,069-case tokenizer parity, 11 converter unit tests. All CPU; no CUDA touched.

## What was open after this iteration (closed in iteration 15)

Block formation, the noise token's role, the feature fold, and the markov/confidence heads' draft-time use
were not derivable from the checkpoint at this point. Iteration 15 grounds them in the community driver
the official checkpoint validates against (llama.cpp PR #33875) and implements the chain tail:
`docs/models/ernie55-dspark-chain.md`. Still open there: how the hyper-connection streams wrap a draft
stage, and the verify-side confidence policy. Rope parameters beyond the HCA mirror remain an assumption
(the stage uses the HCA rope base), consistent with the driver's plain-rope draft layers.
