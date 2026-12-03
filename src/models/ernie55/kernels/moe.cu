// src/models/ernie55/kernels/moe.cu - see moe.hpp. The head math lives in BASALT_HD functions so nvcc and
// the host compiler compile the identical code: the CUDA kernels and the CPU fallback differ only in how
// tokens/logits are iterated. Without a toolkit this file is plain C++ (compile with `-x c++`); the CMake
// build compiles it with nvcc and takes the GPU path.
#include "models/ernie55/kernels/moe.hpp"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define BASALT_HD __host__ __device__
#else
#define BASALT_HD
#endif

#include <cmath>
#include <cstddef>
#include <cstring>

namespace basalt::models::ernie55::kernels {

namespace {

BASALT_HD float dot_f32(const float* a, const float* b, int n) {
    double acc = 0.0;  // double accumulation, like the CPU reference, keeps the parity bound at fp32 rounding
    for (int i = 0; i < n; ++i) acc += (double) a[i] * b[i];
    return (float) acc;
}

BASALT_HD float sigmoid_f(float v) { return 1.f / (1.f + exp(-v)); }
BASALT_HD float situ_gate_f(float v, float beta) { return beta * tanh(v / beta) * sigmoid_f(v); }
BASALT_HD float situ_up_f(float v, float lb) { return lb > 0.f ? lb * tanh(v / lb) : v; }

// MXFP4, transcribed from artifact/dequant.hpp (dequantize_row_mxfp4 + ggml_e8m0_to_fp32_half):
// d = 2^(e - 128), low nibble element j, high nibble j + 16.
BASALT_HD float e8m0_to_fp32_half(unsigned char x) {
    const unsigned int bits = x < 2 ? 0x00200000u << x : (unsigned int)(x - 1) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

BASALT_HD float kvalue_fp4(int i) {
    const signed char kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return (float) kv[i & 15];
}

// Dot of one packed ggml MXFP4 row (n/32 blocks of 17 bytes) with x[n], double accumulation.
BASALT_HD float mxfp4_dot(const unsigned char* row, const float* x, int n) {
    double acc = 0.0;
    for (int b = 0; b < n / 32; ++b) {
        const unsigned char* blk = row + (size_t) b * 17;
        const float d = e8m0_to_fp32_half(blk[0]);
        const unsigned char* qs = blk + 1;
        for (int j = 0; j < 16; ++j) {
            acc += (double) (kvalue_fp4(qs[j] & 0x0F) * d) * x[b * 32 + j];
            acc += (double) (kvalue_fp4(qs[j] >> 4) * d) * x[b * 32 + j + 16];
        }
    }
    return (float) acc;
}

// One token of the latent MoE. scratch_t: routed [latent] | acc [latent] | act [ff] | probs [n_expert] |
// wsel [n_expert]. sel_t: n_used selected expert indices.
BASALT_HD void situ_moe_token(const float* x, const float* gate_inp, const float* probs_b,
                              const float* exp_scale, const float* latent_down, const float* latent_norm,
                              const float* latent_up, const float* sh_gate, const float* sh_up,
                              const float* sh_down, const unsigned char* experts, uint64_t blob_bytes,
                              int H, int n_expert, int n_used, int latent, int ff, float situ_beta,
                              float situ_lb, float rms_eps, float* scratch_t, int* sel_t, float* out) {
    float* routed = scratch_t;
    float* acc = scratch_t + latent;
    float* act = acc + latent;
    float* probs = act + ff;
    float* wsel = probs + n_expert;

    for (int e = 0; e < n_expert; ++e) {
        probs[e] = sigmoid_f(dot_f32(gate_inp + (size_t) e * H, x, H)) +
                   sigmoid_f(dot_f32(gate_inp + (size_t) (n_expert + e) * H, x, H));
        wsel[e] = 0.f;
    }
    // top n_used by probs + bias; ascending scan with strict > keeps the first index on ties, matching the
    // reference's stable sort
    for (int k = 0; k < n_used; ++k) {
        int best = -1;
        float bs = 0.f;
        for (int e = 0; e < n_expert; ++e) {
            bool taken = false;
            for (int j = 0; j < k; ++j) taken |= sel_t[j] == e;
            if (taken) continue;
            const float s = probs[e] + probs_b[e];
            if (best < 0 || s > bs) {
                best = e;
                bs = s;
            }
        }
        sel_t[k] = best;
    }
    double w_sum = 0.0;
    for (int k = 0; k < n_used; ++k) w_sum += probs[sel_t[k]];
    w_sum = w_sum > 1e-20 ? w_sum : 1e-20;
    for (int k = 0; k < n_used; ++k) {
        const int e = sel_t[k];
        wsel[e] = (float) (probs[e] * exp_scale[e] / w_sum);
    }

    for (int d = 0; d < latent; ++d)
        routed[d] = dot_f32(latent_down + (size_t) d * H, x, H);
    for (int d = 0; d < latent; ++d) acc[d] = 0.f;
    const uint64_t rb_lat = (uint64_t) latent / 32 * 17, rb_ff = (uint64_t) ff / 32 * 17;
    for (int k = 0; k < n_used; ++k) {
        const unsigned char* blob = experts + (size_t) sel_t[k] * blob_bytes;
        const unsigned char* w1 = blob;                        // [ff][latent]
        const unsigned char* w3 = blob + (uint64_t) ff * rb_lat;   // [ff][latent]
        const unsigned char* w2 = blob + 2 * (uint64_t) ff * rb_lat;  // [latent][ff]
        for (int i = 0; i < ff; ++i) {
            const float g1 = mxfp4_dot(w1 + (size_t) i * rb_lat, routed, latent);
            const float u = mxfp4_dot(w3 + (size_t) i * rb_lat, routed, latent);
            act[i] = situ_gate_f(g1, situ_beta) * situ_up_f(u, situ_lb);
        }
        const float w = wsel[sel_t[k]];
        for (int d = 0; d < latent; ++d)
            acc[d] += w * mxfp4_dot(w2 + (size_t) d * rb_ff, act, ff);
    }
    // latent rmsnorm, then up; shared expert on x; sum
    double ss = 0.0;
    for (int d = 0; d < latent; ++d) ss += (double) acc[d] * acc[d];
    const float inv = 1.f / (float) sqrt(ss / latent + rms_eps);
    for (int d = 0; d < latent; ++d) acc[d] = acc[d] * inv * latent_norm[d];
    for (int i = 0; i < ff; ++i) {
        const float g1 = dot_f32(sh_gate + (size_t) i * H, x, H);
        const float u = dot_f32(sh_up + (size_t) i * H, x, H);
        act[i] = situ_gate_f(g1, situ_beta) * situ_up_f(u, situ_lb);
    }
    for (int d = 0; d < H; ++d)
        out[d] = dot_f32(latent_up + (size_t) d * latent, acc, latent) +
                 dot_f32(sh_down + (size_t) d * ff, act, ff);
}

#if defined(__CUDACC__)
__global__ void situ_moe_kernel(const float* x, const float* gate_inp, const float* probs_b,
                                const float* exp_scale, const float* latent_down, const float* latent_norm,
                                const float* latent_up, const float* sh_gate, const float* sh_up,
                                const float* sh_down, const unsigned char* experts, uint64_t blob_bytes,
                                int T, int H, int n_expert, int n_used, int latent, int ff,
                                float situ_beta, float situ_lb, float rms_eps, float* scratch,
                                int* sel_scratch, float* out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const size_t per = (size_t) 2 * latent + ff + 2 * n_expert;
    situ_moe_token(x + (size_t) t * H, gate_inp, probs_b, exp_scale, latent_down, latent_norm, latent_up,
                   sh_gate, sh_up, sh_down, experts, blob_bytes, H, n_expert, n_used, latent, ff,
                   situ_beta, situ_lb, rms_eps, scratch + (size_t) t * per, sel_scratch + (size_t) t * n_used,
                   out + (size_t) t * H);
}

__global__ void multimax_kernel(const float* logits, const float* mm, int n, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float l = logits[i];
    const float b0 = fmaxf(mm[0] - l, 0.f), a1 = fmaxf(l - mm[1], 0.f);
    const float b2 = fmaxf(mm[2] - l, 0.f), a3 = fmaxf(l - mm[3], 0.f);
    out[i] = l + mm[4] * b0 + mm[5] * a1 + mm[6] * b2 * b2 + mm[7] * a3 * a3;
}
#endif

#if defined(__CUDACC__)
struct Stage {
    float* p = nullptr;
    size_t n = 0;
    bool alloc(size_t floats) {
        n = floats;
        return cudaMalloc(&p, (floats ? floats : 1) * sizeof(float)) == cudaSuccess;
    }
    bool up(const float* src) { return cudaMemcpy(p, src, n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess; }
    bool down(float* dst) { return cudaMemcpy(dst, p, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess; }
    void free() { cudaFree(p); }
};
#endif

}  // namespace

bool moe_kernels_are_cuda() {
#if defined(__CUDACC__)
    return true;
#else
    return false;
#endif
}

bool situ_moe_forward(const float* x, const float* gate_inp, const float* probs_b, const float* exp_scale,
                      const float* latent_down, const float* latent_norm, const float* latent_up,
                      const float* sh_gate, const float* sh_up, const float* sh_down,
                      const unsigned char* experts, uint64_t blob_bytes, int T, int H, int n_expert,
                      int n_used, int latent, int ff, float situ_beta, float situ_lb, float rms_eps,
                      float* scratch, int* sel_scratch, float* out) {
    if (!x || !gate_inp || !probs_b || !exp_scale || !latent_down || !latent_norm || !latent_up ||
        !sh_gate || !sh_up || !sh_down || !experts || !scratch || !sel_scratch || !out)
        return false;
    if (T <= 0 || H <= 0 || n_expert <= 0 || n_used <= 0 || n_used > n_expert || latent <= 0 || ff <= 0 ||
        latent % 32 || ff % 32)
        return false;
    const size_t per = (size_t) 2 * latent + ff + 2 * n_expert;
#if defined(__CUDACC__)
    Stage s_x, s_gate, s_b, s_scale, s_ld, s_ln, s_lu, s_sg, s_su, s_sd, s_scratch, s_out;
    unsigned char* d_experts = nullptr;
    int* d_sel = nullptr;
    const size_t expert_bytes = (size_t) n_expert * blob_bytes;
    bool ok = s_x.alloc((size_t) T * H) && s_gate.alloc((size_t) 2 * n_expert * H) && s_b.alloc(n_expert) &&
              s_scale.alloc(n_expert) && s_ld.alloc((size_t) latent * H) && s_ln.alloc(latent) &&
              s_lu.alloc((size_t) H * latent) && s_sg.alloc((size_t) ff * H) && s_su.alloc((size_t) ff * H) &&
              s_sd.alloc((size_t) H * ff) && s_scratch.alloc((size_t) T * per) && s_out.alloc((size_t) T * H);
    if (ok) ok = cudaMalloc(&d_experts, expert_bytes) == cudaSuccess &&
                 cudaMalloc(&d_sel, (size_t) T * n_used * sizeof(int)) == cudaSuccess;
    if (ok)
        ok = s_x.up(x) && s_gate.up(gate_inp) && s_b.up(probs_b) && s_scale.up(exp_scale) &&
             s_ld.up(latent_down) && s_ln.up(latent_norm) && s_lu.up(latent_up) && s_sg.up(sh_gate) &&
             s_su.up(sh_up) && s_sd.up(sh_down) &&
             cudaMemcpy(d_experts, experts, expert_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        const int threads = 64, blocks = (T + threads - 1) / threads;
        situ_moe_kernel<<<blocks, threads>>>(s_x.p, s_gate.p, s_b.p, s_scale.p, s_ld.p, s_ln.p, s_lu.p,
                                             s_sg.p, s_su.p, s_sd.p, d_experts, blob_bytes, T, H, n_expert,
                                             n_used, latent, ff, situ_beta, situ_lb, rms_eps, s_scratch.p,
                                             d_sel, s_out.p);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) ok = s_out.down(out);
    s_x.free(); s_gate.free(); s_b.free(); s_scale.free(); s_ld.free(); s_ln.free(); s_lu.free();
    s_sg.free(); s_su.free(); s_sd.free(); s_scratch.free(); s_out.free();
    cudaFree(d_experts);
    cudaFree(d_sel);
    return ok;
#else
    for (int t = 0; t < T; ++t)
        situ_moe_token(x + (size_t) t * H, gate_inp, probs_b, exp_scale, latent_down, latent_norm,
                       latent_up, sh_gate, sh_up, sh_down, experts, blob_bytes, H, n_expert, n_used, latent,
                       ff, situ_beta, situ_lb, rms_eps, scratch + (size_t) t * per,
                       sel_scratch + (size_t) t * n_used, out + (size_t) t * H);
    return true;
#endif
}

bool multimax_forward(const float* logits, const float* mm, int n, float* out) {
    if (!logits || !mm || !out) return false;
    if (n <= 0) return false;
#if defined(__CUDACC__)
    Stage s_in, s_mm, s_out;
    bool ok = s_in.alloc(n) && s_mm.alloc(8) && s_out.alloc(n);
    if (ok) ok = s_in.up(logits) && s_mm.up(mm);
    if (ok) {
        const int threads = 256, blocks = (n + threads - 1) / threads;
        multimax_kernel<<<blocks, threads>>>(s_in.p, s_mm.p, n, s_out.p);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) ok = s_out.down(out);
    s_in.free();
    s_mm.free();
    s_out.free();
    return ok;
#else
    for (int i = 0; i < n; ++i) {
        const float l = logits[i];
        const float b0 = mm[0] - l > 0.f ? mm[0] - l : 0.f, a1 = l - mm[1] > 0.f ? l - mm[1] : 0.f;
        const float b2 = mm[2] - l > 0.f ? mm[2] - l : 0.f, a3 = l - mm[3] > 0.f ? l - mm[3] : 0.f;
        out[i] = l + mm[4] * b0 + mm[5] * a1 + mm[6] * b2 * b2 + mm[7] * a3 * a3;
    }
    return true;
#endif
}

}  // namespace basalt::models::ernie55::kernels
