# ERNIE 5.5 Flash Preview: MLA-DSA attention + lightning indexer kernels, parity-checked

Iteration 7, 2026-11-29. Both MLA-DSA kernels now exist next to the HCA kernel: the absorbed-query
attention core and the lightning indexer. Attention is held to the CPU reference at 1.2e-6 max relative
difference, the indexer at exactly 0. Still no decode; three kernels are not a model.

## What landed

- `src/models/ernie55/kernels/mla_attention.hpp` / `.cu` - two kernels:
  - `mla_attention_forward()`: for every (token, head), softmax-with-sink over j <= t of
    scale * (q_abs . kv_c[j] + q_pe . k_pe[j]), the weighted sum of kv_c through a scratch latent buffer,
    then the per-head v_b rows of kv_b. Output is per head, pre-VHA.
  - `mla_indexer_forward()`: the full causal T x T lightning-indexer score matrix
    (sum over heads of relu(iq . ik) * iw), -inf above the diagonal.
  - Same structure as the HCA kernel: one BASALT_HD function per core compiled by both nvcc and the host
    compiler, so the CUDA kernel and the CPU fallback cannot drift; one thread per output; staging copies
    per call. Correctness-first, not tuned.
- `ref.cpp` refactor, no math change: `mla_forward` split into `mla_prepare` (low-rank query, absorbed q,
  roped q_pe/k_pe, normed kv_c, gate, indexer inputs - all flattened the way the kernels consume them),
  `mla_attention_ref` (one token-head) and `mla_indexer_ref` (one score). The float64-oracle cross-check
  reproduces the pre-refactor numbers bit-for-bit (1.1e-4 / 1.2e-4 / 2.2e-5).
- `src/models/ernie55/kernel_test_mla.cpp` - loads a converted pack, prepares inputs with `mla_prepare`,
  runs both kernels and both reference cores over all 64 tokens and compares elementwise, including the
  -inf causality mask. Prints `path: cuda` or `path: cpu fallback`.
- CMake: `mla_attention.cu` in `model_ernie55`; `ernie55_mla_kernel_test` wired as a `basalt_cpu_test`.

## Verification

- **Here (no CUDA toolkit, no GPU):** host path. Attention vs `mla_attention_ref` over 64 tokens x 2
  heads: max rel diff **1.21e-6** (tolerance 1e-5). Indexer vs `mla_indexer_ref` over the full 64 x 64
  matrix: **exactly 0** (identical operation order). `ernie55_ref_test` (with oracle), `contract_test`,
  `pack_test`, the HCA `kernel_test` all still pass; converter suite 121 passed.
- **On a GPU box:** the same file compiles with nvcc and `ernie55_mla_kernel_test PACK` takes the CUDA
  path (`path: cuda`). **Not yet run anywhere** - like the HCA kernel, the first GPU execution happens on
  Ash's box.

Honest status: three kernels (HCA attention, MLA attention, indexer), all parity-checked on CPU only. The
GPU paths have never executed; launch bugs can only show up on a real card. Still no end-to-end forward
(the projections, norms, rope, VHA, gate and o live in the reference, not in kernels), no MoE, no
tokenizer, no serve path, no tokens, no speed numbers.

## Next gate

The C++ `pretok_ernie5` splitter (the digit-split regex is already oracle-verified on the Python side
against HF tokenizers, 2,106 cases), so a prompt can actually reach the layers; then the serve dialect.
After that the remaining math moves to kernels: the compressor, rope/norm helpers, VHA, and the absorbed
matvec projections.
