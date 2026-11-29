// src/models/ernie55/kernels/mla_attention.hpp - the MLA-DSA attention core and lightning indexer kernels,
// second and third kernels of the ERNIE 5.5 port. mla_attention_forward matches ref::mla_attention_ref:
// for every (token, head), softmax-with-sink over j <= t of scale * (q_abs . kv_c[j] + q_pe . k_pe[j]),
// weighted sum of kv_c, then the per-head v_b rows of kv_b - output pre-VHA. mla_indexer_forward matches
// ref::mla_indexer_ref: the full T x T causal score matrix (-inf above the diagonal). Inputs are the
// prepared fp32 buffers from ref::mla_prepare. Same structure as hca_attention: one BASALT_HD function per
// core compiled by nvcc and the host compiler, a sequential CPU fallback without a toolkit, and
// correctness-first execution (one thread per output, staging copies per call - tuning is later work).
#pragma once

namespace basalt::models::ernie55::kernels {

/// q_abs: [T*nh*kv_lora]; q_pe: [T*nh*rot]; kv_c: [T*kv_lora]; k_pe: [T*rot]; kv_b: the full kv_b matrix,
/// rows h*(nope+v)+nope+r (stride kv_lora) are head h's v_b rows; sinks: [nh]; out: [T*nh*v].
/// Returns false on a CUDA failure (the CPU fallback cannot fail).
bool mla_attention_forward(const float* q_abs, const float* q_pe, const float* kv_c, const float* k_pe,
                           const float* kv_b, const float* sinks, int T, int nh, int kv_lora, int rot,
                           int nope, int v, float* out);

/// iq: [T*idx_heads*idx_dim]; ik: [T*idx_dim]; iw: [T*idx_heads]; out: [T*T], -inf for j > t.
/// Returns false on a CUDA failure (the CPU fallback cannot fail).
bool mla_indexer_forward(const float* iq, const float* ik, const float* iw, int T, int idx_heads,
                         int idx_dim, float* out);

/// True when this build runs these kernels on the GPU. The parity test prints the path it checked.
bool mla_kernels_are_cuda();

}  // namespace basalt::models::ernie55::kernels
