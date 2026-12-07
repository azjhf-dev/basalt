---
id: ernie55-dspark-contract
type: doc
aliases: [ernie55-dspark]
---
# ERNIE 5.5 DSpark drafter: the structural contract

Iteration 13, 2026-12-05. The Preview's MTP drafter (`model.mtp.*`, kept raw by the converter in
`dspark/raw` + `dspark/manifest.json`) now has an enforced structure: `src/models/ernie55/dspark.{hpp,cpp}`
resolves the manifest into typed stage/head views and validates the whole thing, and `open_pack` refuses a
pack whose drafter breaks the contract.

## What the real drafter is (from the safetensors headers, shards 119-128)

- **3 full stages** (`model.mtp.0/1/2`; the 43-layer model names draft target layers 40-42 via
  `dspark_target_layer_ids`). Each stage is a full HCA block WITHOUT the compressor plus the latent MoE:
  q_down/q_up, kv, o_group, o_proj linears (FP8 + F32 scale grids), q/kv layernorms, attn_sink, VHA
  postmix, gate_proj, both hyper-connection sets, and the complete latent-MoE stack (dual router,
  correction bias, routed scaling, latent norm, fc1/fc2 latent projections, shared expert, 512 routed
  MXFP4 experts).
- **Shared heads**: `markov_head.markov_w1 [256, 201216]` / `markov_w2 [201216, 256]` (a rank-256
  bottleneck over the 201,216-token vocab), `confidence_head.projection [1, 4352]` (= hidden + rank),
  `feature_projection [4096, 12288]` (folds the 3 stages to hidden) + `feature_norm`, the drafter's own
  `mhc_contract` head, and a final `norm`.

The config confirms: `dspark_block_size 7`, `dspark_markov_rank 256`, `dspark_noise_token_id 1024`,
`dspark_target_layer_ids [40,41,42]`, `mtp_shared_last_layer`, `use_dense_mtp false`.

## What this is not

The contract is structural. The draft/verify semantics (block formation, noise token, markov/confidence
chain, feature fold, target-layer convention) are not derivable from the checkpoint; they are grounded in
the community driver the official checkpoint validates against (llama.cpp PR #33875, which supersedes the
Base-only PR #31925) and live in `docs/models/ernie55-dspark-chain.md`. The code says so wherever
semantics would be a guess.

## Validation rules (resolve_dspark)

Per stage: the exact non-expert tensor set with the checkpoint's dtypes (BF16 norms/routers, F32 scalars
and hyper-connections, FP8+E4M3 linears with their F32 scale grids, including the checkpoint's own
inconsistent `linear_o_group_proj_scale_inv` suffix), geometry-derived shapes (hidden, latent, expert ff,
expert count, 4H hyper-connection projections), n_expert MXFP4 experts with checked code/scale shapes, and
shape equality of stages 1-2 against stage 0 (the geometry does not pin the MTP attention dims, so
consistency across stages is the check). Heads: shapes derived from vocab, hidden and the markov rank.
Anything unknown hanging off `model.mtp.*` is refused.

The tiny synthetic checkpoint now writes the full tiny drafter (3 stages, 4 experts each, all shared
heads), so `test_build_pack` exercises the real path and `open_pack` enforces the contract on every test
pack.

## Test

```
g++ -std=c++17 -I include -I src src/core/model_file.cpp src/platform/file.cpp \
    src/platform/memory.cpp src/models/ernie55/pack.cpp src/models/ernie55/ref.cpp \
    src/models/ernie55/dspark.cpp src/models/ernie55/dspark_test.cpp -o /tmp/ernie55_dspark_test
/tmp/ernie55_dspark_test /tmp/tiny-ernie55.basalt
```

Covers a synthetic manifest (positive case plus missing-tensor, unknown-head and misplaced-head refusals)
and the converted tiny pack end to end. Full regression green: pack/ref/contract/kernel/MLA/hc-moe/dspark
suites, 7,069-case tokenizer parity on the real vocabulary, 11 converter unit tests. All CPU; no CUDA
touched, nothing GPU-executed.
