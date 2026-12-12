// src/models/ernie55/kernels/dspark_chain.hpp - the DSpark chain tail kernel: per draft-block column,
// the markov bias (markov_w1 column gather of the previous draw, then the markov_w2 matvec added to the
// base logits), the confidence head (sigmoid over [hidden; m]), and multimax with llama's masked_fill
// semantics (multimax(clamp(x, +-1e30)) + (x - clamp)), then the in-chain argmax that conditions the
// next column. Matches ref::dstage_chain exactly. Grounded in llama.cpp PR #33875's
// build_dspark_markov_head (bias pre-multimax, argmax post-multimax).
// On CUDA builds dspark_chain_forward runs on the GPU; without CUDA a sequential CPU fallback runs the
// identical math, which is how the parity test runs on machines without a toolkit.
// Correctness-first: the columns are inherently sequential (each conditions on the previous draw);
// within a column the logits are element-parallel over the vocab and the argmax is one scan - tuning
// (warp reductions, fusing) is a later iteration.
#pragma once

#include <cstdint>

namespace basalt::models::ernie55::kernels {

struct DsparkChainArgs {
    const float* markov_w1;  // [R][V] row-major: column prev is the previous draw's bias bottleneck
    const float* markov_w2;  // [V][R] row-major
    const float* conf_proj;  // [H + R]
    const float* multimax;   // [8]: 4 ranges then 4 ts (ernie55.logit_multimax)
    const float* hidden;     // [B][H] the draft block's normed hidden states
    const float* base;       // [B][V] the block's lm_head logits
    int B, V, H, R;
    int32_t anchor;          // the anchor token id: column 0's "previous draw"
    float* out_logits;       // [B][V] final logits (base + markov bias, multimax'd)
    float* out_conf;         // [B]
    int32_t* out_drafted;    // [B-1]: the chain's in-argmax draws (the last column only conditions)
};

/// Runs the chain tail. Returns false on bad args or a CUDA failure (the CPU fallback cannot fail).
bool dspark_chain_forward(const DsparkChainArgs& a);

/// True when this build runs dspark_chain_forward on the GPU. The parity test prints the path.
bool dspark_chain_forward_is_cuda();

}  // namespace basalt::models::ernie55::kernels
