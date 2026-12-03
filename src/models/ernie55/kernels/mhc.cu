// src/models/ernie55/kernels/mhc.cu - see mhc.hpp. The head math lives in BASALT_HD functions so nvcc and
// the host compiler compile the identical code: the CUDA kernels and the CPU fallback differ only in how
// tokens are iterated. Without a toolkit this file is plain C++ (compile with `-x c++`); the CMake build
// compiles it with nvcc and takes the GPU path.
#include "models/ernie55/kernels/mhc.hpp"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define BASALT_HD __host__ __device__
#else
#define BASALT_HD
#endif

#include <cmath>
#include <cstddef>

namespace basalt::models::ernie55::kernels {

namespace {

BASALT_HD float dot_f32(const float* a, const float* b, int n) {
    double acc = 0.0;  // double accumulation, like the CPU reference, keeps the parity bound at fp32 rounding
    for (int i = 0; i < n; ++i) acc += (double) a[i] * b[i];
    return (float) acc;
}

BASALT_HD float sigmoid_f(float v) { return 1.f / (1.f + exp(-v)); }

// One token's mixes. streams_t points at the token's [hc*H] flat streams. comb is [src*hc + dst]; the
// hc x hc matrix lives in registers (hc is 4 on every mHC variant this engine supports).
BASALT_HD void mhc_mixes_token(const float* streams_t, const float* fn, const float* scale,
                               const float* base, int H, int hc, int n_mix, float rms_eps, float hc_eps,
                               int sinkhorn_iters, float* pre, float* post, float* comb) {
    const int flat_n = hc * H;
    double ss = 0.0;
    for (int i = 0; i < flat_n; ++i) ss += (double) streams_t[i] * streams_t[i];
    const float rms = (float) sqrt(ss / flat_n) + rms_eps;
    float mixes[24];
    for (int r = 0; r < n_mix; ++r) mixes[r] = dot_f32(fn + (size_t) r * flat_n, streams_t, flat_n) / rms;
    for (int s = 0; s < hc; ++s) {
        pre[s] = sigmoid_f(mixes[s] * scale[0] + base[s]) + hc_eps;
        post[s] = 2.f * sigmoid_f(mixes[hc + s] * scale[1] + base[hc + s]);
    }
    for (int i = 0; i < hc * hc; ++i) comb[i] = mixes[2 * hc + i] * scale[2] + base[2 * hc + i];
    // softmax over dst per src, then +eps, then Sinkhorn (one src-normalization, then iters-1 rounds of
    // dst/src normalizations), eps added to every sum - the same order as ref::hc_mixes.
    for (int src = 0; src < hc; ++src) {
        float mx = comb[src * hc];
        for (int dst = 1; dst < hc; ++dst) mx = mx > comb[src * hc + dst] ? mx : comb[src * hc + dst];
        double den = 0.0;
        for (int dst = 0; dst < hc; ++dst) {
            comb[src * hc + dst] = (float) exp((double) comb[src * hc + dst] - mx);
            den += comb[src * hc + dst];
        }
        for (int dst = 0; dst < hc; ++dst) comb[src * hc + dst] = (float) (comb[src * hc + dst] / den);
    }
    for (int i = 0; i < hc * hc; ++i) comb[i] += hc_eps;
    for (int it = 0; it < sinkhorn_iters; ++it) {
        if (it > 0) {  // norm_rows: over dst per src
            for (int src = 0; src < hc; ++src) {
                double s = hc_eps;
                for (int dst = 0; dst < hc; ++dst) s += comb[src * hc + dst];
                for (int dst = 0; dst < hc; ++dst) comb[src * hc + dst] = (float) (comb[src * hc + dst] / s);
            }
        }
        // norm_cols: over src per dst
        for (int dst = 0; dst < hc; ++dst) {
            double s = hc_eps;
            for (int src = 0; src < hc; ++src) s += comb[src * hc + dst];
            for (int src = 0; src < hc; ++src) comb[src * hc + dst] = (float) (comb[src * hc + dst] / s);
        }
    }
}

// One token of the trunk head: standard rms-norm (rsqrt(mean + eps)), one [hc][hc*H] projection, sigmoid.
BASALT_HD void mhc_head_token(const float* streams_t, const float* fn, const float* scale,
                              const float* base, int H, int hc, float rms_eps, float hc_eps, float* out) {
    const int flat_n = hc * H;
    double ss = 0.0;
    for (int i = 0; i < flat_n; ++i) ss += (double) streams_t[i] * streams_t[i];
    const float inv = (float) (1.0 / sqrt(ss / flat_n + rms_eps));
    for (int d = 0; d < H; ++d) out[d] = 0.f;
    for (int s = 0; s < hc; ++s) {
        double acc = 0.0;
        for (int i = 0; i < flat_n; ++i)
            acc += (double) fn[(size_t) s * flat_n + i] * (streams_t[i] * inv);
        const float p = sigmoid_f((float) acc * scale[0] + base[s]) + hc_eps;
        for (int d = 0; d < H; ++d) out[d] += p * streams_t[s * H + d];
    }
}

#if defined(__CUDACC__)
__global__ void mhc_mixes_kernel(const float* streams, const float* fn, const float* scale,
                                 const float* base, int T, int H, int hc, int n_mix, float rms_eps,
                                 float hc_eps, int sinkhorn_iters, float* pre, float* post, float* comb) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    mhc_mixes_token(streams + (size_t) t * hc * H, fn, scale, base, H, hc, n_mix, rms_eps, hc_eps,
                    sinkhorn_iters, pre + (size_t) t * hc, post + (size_t) t * hc,
                    comb + (size_t) t * hc * hc);
}

__global__ void mhc_combine_pre_kernel(const float* streams, const float* pre, int T, int H, int hc,
                                       float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int t = idx / H, d = idx % H;
    double acc = 0.0;
    for (int s = 0; s < hc; ++s) acc += (double) pre[(size_t) t * hc + s] * streams[((size_t) t * hc + s) * H + d];
    out[idx] = (float) acc;
}

__global__ void mhc_post_combine_kernel(const float* x, const float* streams, const float* post,
                                        const float* comb, int T, int H, int hc, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;  // one per (token, dst)
    if (idx >= T * hc) return;
    const int t = idx / hc, dst = idx % hc;
    float* o = out + (size_t) idx * H;
    const float* xt = x + (size_t) t * H;
    const float p = post[idx];
    for (int d = 0; d < H; ++d) {
        double acc = (double) xt[d] * p;
        for (int src = 0; src < hc; ++src)
            acc += (double) streams[((size_t) t * hc + src) * H + d] * comb[(size_t) t * hc * hc + src * hc + dst];
        o[d] = (float) acc;
    }
}

__global__ void mhc_head_kernel(const float* streams, const float* fn, const float* scale,
                                const float* base, int T, int H, int hc, float rms_eps, float hc_eps,
                                float* out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    mhc_head_token(streams + (size_t) t * hc * H, fn, scale, base, H, hc, rms_eps, hc_eps,
                   out + (size_t) t * H);
}
#endif

// Staging helpers: every forward call copies its inputs to the device, runs, copies back. Simple beats fast.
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

bool mhc_kernels_are_cuda() {
#if defined(__CUDACC__)
    return true;
#else
    return false;
#endif
}

bool mhc_mixes_forward(const float* streams, const float* fn, const float* scale, const float* base, int T,
                       int H, int hc, int n_mix, float rms_eps, float hc_eps, int sinkhorn_iters,
                       float* pre, float* post, float* comb) {
    if (!streams || !fn || !scale || !base || !pre || !post || !comb) return false;
    if (T <= 0 || H <= 0 || hc <= 0 || hc > 4 || n_mix != (2 + hc) * hc || sinkhorn_iters < 1) return false;
#if defined(__CUDACC__)
    Stage s_streams, s_fn, s_scale, s_base, s_pre, s_post, s_comb;
    const size_t nst = (size_t) T * hc * H, nmix = (size_t) n_mix * hc * H;
    bool ok = s_streams.alloc(nst) && s_fn.alloc(nmix) && s_scale.alloc(3) && s_base.alloc(n_mix) &&
              s_pre.alloc((size_t) T * hc) && s_post.alloc((size_t) T * hc) &&
              s_comb.alloc((size_t) T * hc * hc);
    if (ok) ok = s_streams.up(streams) && s_fn.up(fn) && s_scale.up(scale) && s_base.up(base);
    if (ok) {
        const int threads = 128, blocks = (T + threads - 1) / threads;
        mhc_mixes_kernel<<<blocks, threads>>>(s_streams.p, s_fn.p, s_scale.p, s_base.p, T, H, hc, n_mix,
                                              rms_eps, hc_eps, sinkhorn_iters, s_pre.p, s_post.p, s_comb.p);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) ok = s_pre.down(pre) && s_post.down(post) && s_comb.down(comb);
    s_streams.free(); s_fn.free(); s_scale.free(); s_base.free(); s_pre.free(); s_post.free(); s_comb.free();
    return ok;
#else
    for (int t = 0; t < T; ++t)
        mhc_mixes_token(streams + (size_t) t * hc * H, fn, scale, base, H, hc, n_mix, rms_eps, hc_eps,
                        sinkhorn_iters, pre + (size_t) t * hc, post + (size_t) t * hc,
                        comb + (size_t) t * hc * hc);
    return true;
#endif
}

bool mhc_combine_pre_forward(const float* streams, const float* pre, int T, int H, int hc, float* out) {
    if (!streams || !pre || !out) return false;
    if (T <= 0 || H <= 0 || hc <= 0 || hc > 4) return false;
#if defined(__CUDACC__)
    Stage s_streams, s_pre, s_out;
    const size_t nst = (size_t) T * hc * H, nt = (size_t) T * H;
    bool ok = s_streams.alloc(nst) && s_pre.alloc((size_t) T * hc) && s_out.alloc(nt);
    if (ok) ok = s_streams.up(streams) && s_pre.up(pre);
    if (ok) {
        const int threads = 256, blocks = ((int) nt + threads - 1) / threads;
        mhc_combine_pre_kernel<<<blocks, threads>>>(s_streams.p, s_pre.p, T, H, hc, s_out.p);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) ok = s_out.down(out);
    s_streams.free(); s_pre.free(); s_out.free();
    return ok;
#else
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < H; ++d) {
            double acc = 0.0;
            for (int s = 0; s < hc; ++s)
                acc += (double) pre[(size_t) t * hc + s] * streams[((size_t) t * hc + s) * H + d];
            out[(size_t) t * H + d] = (float) acc;
        }
    return true;
#endif
}

bool mhc_post_combine_forward(const float* x, const float* streams, const float* post, const float* comb,
                              int T, int H, int hc, float* out) {
    if (!x || !streams || !post || !comb || !out) return false;
    if (T <= 0 || H <= 0 || hc <= 0 || hc > 4) return false;
#if defined(__CUDACC__)
    Stage s_x, s_streams, s_post, s_comb, s_out;
    const size_t nst = (size_t) T * hc * H, nt = (size_t) T * H;
    bool ok = s_x.alloc(nt) && s_streams.alloc(nst) && s_post.alloc((size_t) T * hc) &&
              s_comb.alloc((size_t) T * hc * hc) && s_out.alloc(nst);
    if (ok) ok = s_x.up(x) && s_streams.up(streams) && s_post.up(post) && s_comb.up(comb);
    if (ok) {
        const int n = T * hc, threads = 128, blocks = (n + threads - 1) / threads;
        mhc_post_combine_kernel<<<blocks, threads>>>(s_x.p, s_streams.p, s_post.p, s_comb.p, T, H, hc,
                                                     s_out.p);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) ok = s_out.down(out);
    s_x.free(); s_streams.free(); s_post.free(); s_comb.free(); s_out.free();
    return ok;
#else
    for (int t = 0; t < T; ++t)
        for (int dst = 0; dst < hc; ++dst) {
            float* o = out + ((size_t) t * hc + dst) * H;
            const float p = post[(size_t) t * hc + dst];
            for (int d = 0; d < H; ++d) {
                double acc = (double) x[(size_t) t * H + d] * p;
                for (int src = 0; src < hc; ++src)
                    acc += (double) streams[((size_t) t * hc + src) * H + d] *
                           comb[(size_t) t * hc * hc + src * hc + dst];
                o[d] = (float) acc;
            }
        }
    return true;
#endif
}

bool mhc_head_forward(const float* streams, const float* fn, const float* scale, const float* base, int T,
                      int H, int hc, float rms_eps, float hc_eps, float* out) {
    if (!streams || !fn || !scale || !base || !out) return false;
    if (T <= 0 || H <= 0 || hc <= 0 || hc > 4) return false;
#if defined(__CUDACC__)
    Stage s_streams, s_fn, s_scale, s_base, s_out;
    const size_t nst = (size_t) T * hc * H, nt = (size_t) T * H;
    bool ok = s_streams.alloc(nst) && s_fn.alloc((size_t) hc * hc * H) && s_scale.alloc(1) &&
              s_base.alloc(hc) && s_out.alloc(nt);
    if (ok) ok = s_streams.up(streams) && s_fn.up(fn) && s_scale.up(scale) && s_base.up(base);
    if (ok) {
        const int threads = 128, blocks = (T + threads - 1) / threads;
        mhc_head_kernel<<<blocks, threads>>>(s_streams.p, s_fn.p, s_scale.p, s_base.p, T, H, hc, rms_eps,
                                             hc_eps, s_out.p);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) ok = s_out.down(out);
    s_streams.free(); s_fn.free(); s_scale.free(); s_base.free(); s_out.free();
    return ok;
#else
    for (int t = 0; t < T; ++t)
        mhc_head_token(streams + (size_t) t * hc * H, fn, scale, base, H, hc, rms_eps, hc_eps,
                       out + (size_t) t * H);
    return true;
#endif
}

}  // namespace basalt::models::ernie55::kernels
