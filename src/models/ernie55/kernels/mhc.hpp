// src/models/ernie55/kernels/mhc.hpp - the mHC-4 hyper-connection kernels: the per-token mixes (mapping
// projection, sigmoid pre/post, softmax + Sinkhorn comb), the pre-combine (block input), the post-combine
// (block output folded back into the streams) and the trunk head. They match ref::hc_mixes,
// ref::hc_combine_pre, ref::hc_post_combine and ref::hc_head exactly. On CUDA builds these run on the GPU;
// without CUDA a sequential CPU fallback runs the identical math, which is how the parity test runs on
// machines without a toolkit. Correctness-first: one thread per token (mixes/head) or per (token, stream)
// (combines), double accumulation like the reference, staging copies per call - tuning is a later iteration.
#pragma once

#include <cstdint>

namespace basalt::models::ernie55::kernels {

/// streams: [T*hc*H] stream-major per token (hc = 4); fn: [n_mix * (hc*H)]; scale: [3]; base: [n_mix].
/// Outputs pre/post: [T*hc], comb: [T*hc*hc] (src*hc + dst). n_mix = (2 + hc) * hc = 24. Returns false on
/// a CUDA failure (the CPU fallback cannot fail) or on invalid arguments.
bool mhc_mixes_forward(const float* streams, const float* fn, const float* scale, const float* base, int T,
                       int H, int hc, int n_mix, float rms_eps, float hc_eps, int sinkhorn_iters,
                       float* pre, float* post, float* comb);

/// out[t] = sum_s pre[t][s] * streams[t][s]: streams [T*hc*H], pre [T*hc], out [T*H].
bool mhc_combine_pre_forward(const float* streams, const float* pre, int T, int H, int hc, float* out);

/// out[t][dst] = x[t] * post[t][dst] + sum_src streams[t][src] * comb[t][src*hc + dst]:
/// x [T*H], streams [T*hc*H], post [T*hc], comb [T*hc*hc], out [T*hc*H].
bool mhc_post_combine_forward(const float* x, const float* streams, const float* post, const float* comb,
                              int T, int H, int hc, float* out);

/// The trunk head: one [hc][hc*H] projection over the standard rms-normed flat, sigmoid + hc_eps, weighted
/// sum. streams [T*hc*H], fn [hc * (hc*H)], scale [1], base [hc], out [T*H].
bool mhc_head_forward(const float* streams, const float* fn, const float* scale, const float* base, int T,
                      int H, int hc, float rms_eps, float hc_eps, float* out);

/// True when this build runs these on the GPU. The parity test prints the path it checked.
bool mhc_kernels_are_cuda();

}  // namespace basalt::models::ernie55::kernels
