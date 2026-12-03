// src/models/ernie55/kernels/moe.hpp - the latent-MoE kernel with SiTU activations and MXFP4 expert
// gather, plus the MultiMax logit head. situ_moe_forward matches ref::moe_forward exactly: split-feature
// sigmoid routing (two stacked routers + correction bias selecting, plain probs weighting), per-expert
// y = w2 @ (situ_gate(w1 @ routed) * situ_up(w3 @ routed)) with the expert rows dequantized on the fly from
// the pack's MXFP4 blob, the latent rmsnorm + up projection, and the shared expert on the token x.
// multimax_forward matches ref::multimax. On CUDA builds these run on the GPU; without CUDA a sequential
// CPU fallback runs the identical math. Correctness-first: one thread per token, expert dots straight off
// the packed rows, double accumulation, staging copies per call - tuning (fused dequant, expert-parallel
// blocks) is a later iteration.
#pragma once

#include <cstdint>

namespace basalt::models::ernie55::kernels {

/// One MoE layer over T tokens.
/// x: [T*H]; gate_inp: [2*n_expert*H] (two stacked routers); probs_b/exp_scale: [n_expert];
/// latent_down: [latent*H], latent_norm: [latent], latent_up: [H*latent]; sh_gate/sh_up: [ff*H],
/// sh_down: [H*ff] (all dequantized float, prepared like the reference's MoeWeights). experts: the raw
/// MXFP4 blob of this layer's n_expert experts, each blob_bytes (gate | up | down ggml MXFP4 rows +
/// 16-byte tail). scratch: T*(2*latent + ff + 2*n_expert) floats; sel_scratch: T*n_used ints.
/// out: [T*H]. Returns false on invalid arguments or a CUDA failure.
bool situ_moe_forward(const float* x, const float* gate_inp, const float* probs_b, const float* exp_scale,
                      const float* latent_down, const float* latent_norm, const float* latent_up,
                      const float* sh_gate, const float* sh_up, const float* sh_down,
                      const unsigned char* experts, uint64_t blob_bytes, int T, int H, int n_expert,
                      int n_used, int latent, int ff, float situ_beta, float situ_lb, float rms_eps,
                      float* scratch, int* sel_scratch, float* out);

/// logits/out: [n]; mm: [8] (4 ranges then 4 ts).
bool multimax_forward(const float* logits, const float* mm, int n, float* out);

/// True when this build runs these on the GPU. The parity test prints the path it checked.
bool moe_kernels_are_cuda();

}  // namespace basalt::models::ernie55::kernels
