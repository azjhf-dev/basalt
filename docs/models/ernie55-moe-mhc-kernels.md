# ERNIE 5.5 Flash: mHC-4, latent-MoE, MultiMax kernels

Iteration 11 adds the CUDA kernels for the iteration-10 math: `kernels/mhc.cu` (per-token mixes with
softmax + Sinkhorn comb, pre/post combines, trunk head), `kernels/moe.cu` (latent MoE with SiTU and MXFP4
expert gather, plus MultiMax). Same dual-compile scheme as the attention kernels: the head math lives in
`BASALT_HD` functions so nvcc and the host compiler compile identical code; without a toolkit the files are
plain C++ and a sequential CPU fallback runs the same math, which is how the parity test runs here.

Correctness-first, matching the attention kernels: one thread per token (mixes/head/MoE) or per
(token, dim/stream) (combines, MultiMax), double accumulation everywhere the reference accumulates in
double, staging copies per call, expert dots straight off the packed MXFP4 rows (`mxfp4_dot`: 17-byte
blocks, E8M0 scale, kvalues nibbles, no per-matrix dequant pass). Tuning (fused dequant, expert-parallel
blocks, persistent caches) is a later iteration.

Notable kernel-side choices:

- The MoE kernel takes its scratch from the caller (routed/acc/act/probs/wsel per token) like the MLA
  kernel's latent scratch, so no per-thread local arrays spill.
- Expert selection picks the top `n_used` of `probs + bias` with an ascending scan and strict `>` (first
  index wins ties), matching the reference's stable sort; the bias only selects, the plain probs weight.
- `comb` layout is `[src*hc + dst]`; the Sinkhorn loop order (one src-normalization, then iters-1 rounds of
  dst/src) matches `ref::sinkhorn` exactly.

## Test status (honest)

`ernie55_hc_moe_kernel_test` on the converted tiny pack: all checks pass on the CPU fallback (no GPU/toolkit
in this sandbox). Kernels vs reference, max abs diff: pre 1.2e-7, post 1.2e-7, comb 0, pre-combine 7.2e-7,
post-combine 1.9e-6, head 4.8e-7; max rel diff: MultiMax 0, latent MoE 2.8e-5. The MoE parity bound is 1e-4
(not the attention kernels' 1e-5): the MoE chains ~6 float32-stored stages and the CPU reference itself
sits ~1e-4 from the float64 numpy oracle on this fixture, so kernel-vs-ref agreement at 2.8e-5 is at the
float32 rounding floor. The kernel path (`path: cuda`) has never executed: first run is Ash's box, via
`ernie55_hc_moe_kernel_test <pack>` which prints the path it took.

Regression: ernie55 ref/kernel/mla/pack/contract tests and the 11 converter tests all pass.
