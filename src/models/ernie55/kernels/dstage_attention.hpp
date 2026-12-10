// src/models/ernie55/kernels/dstage_attention.hpp - the draft stage's windowed attention kernel:
// block-uniform attention over the injected latent ring plus the block's own keys (llama.cpp PR #33875:
// "block queries see the main-KV ring plus every block key"), then the stage tail: inverse rope at the
// query position, VHA postmix, gated o-group projection. Matches ref::dstage_attn_windowed exactly.
// Inputs are the prepared fp32 buffers (q/kv roped, qr the low-rank q, ring latents roped at their
// positions); weights are plain row-major fp32 matrices as ref::load_dstage_attn dequantizes them.
// On CUDA builds dstage_attention_forward runs on the GPU; without CUDA a sequential CPU fallback runs
// the identical math, which is how the parity test runs on machines without a toolkit.
// Correctness-first: one thread per (token, head) for the attention, one per token for the tail, dots
// recomputed per pass - tuning is a later iteration.
#pragma once

#include <cstdint>

namespace basalt::models::ernie55::kernels {

struct DstageAttnArgs {
    const float* q;          // [B*nh*hd] roped queries
    const float* kv;         // [B*hd] roped block keys (also the values)
    const float* qr;         // [B*ql] low-rank q (the gate's input)
    const float* ring_lat;   // [slots*hd] injected latent keys, roped at their positions
    const int64_t* ring_pos; // [slots], -1 = empty slot
    int slots;
    const float* sinks;      // [nh]
    const float* vha;        // [nh*nh] folded postmix (I + V U^T), row-major
    const float* gate;       // [og*ol][ql] row-major
    const float* o_a;        // [og*ol][(nh/og)*hd] row-major
    const float* o_b;        // [H][og*ol] row-major
    int B, nh, hd, ql, og, ol, H;
    int rot;                 // rotated dims at each head's tail (rope offset = hd - rot)
    float rope_base;         // comp_rope_base (the draft stage mirrors the HCA layers' rope)
    float rope_freq_scale;   // 1 / yarn_factor
    int64_t rope_n_ctx_orig;
    float rope_beta_fast, rope_beta_slow;
    int64_t pos0;            // the anchor's sequence position (the block's rope base)
    float* out;              // [B*H]
};

/// Runs the windowed draft attention. Returns false on bad args or a CUDA failure (the CPU fallback
/// cannot fail).
bool dstage_attention_forward(const DstageAttnArgs& a);

/// True when this build runs dstage_attention_forward on the GPU. The parity test prints the path.
bool dstage_attention_forward_is_cuda();

}  // namespace basalt::models::ernie55::kernels
