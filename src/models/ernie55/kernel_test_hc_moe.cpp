// src/models/ernie55/kernel_test_hc_moe.cpp - parity between the mHC-4 / latent-MoE / MultiMax CUDA
// kernels and the CPU reference. Loads a converted tiny pack (argv[1]), loads the layer-0 attention mHC
// weights, the trunk head and the layer-1 MoE weights with the reference loaders, runs the kernels (GPU on
// CUDA builds, the identical-math CPU fallback otherwise) and the reference functions on the same seeded
// inputs, and compares every output element. Prints which path ran.
#include "models/ernie55/kernels/mhc.hpp"
#include "models/ernie55/kernels/moe.hpp"
#include "models/ernie55/ref.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::ernie55;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    check(!kernels::mhc_mixes_forward(nullptr, nullptr, nullptr, nullptr, 0, 0, 4, 24, 0.f, 0.f, 20,
                                      nullptr, nullptr, nullptr),
          "mixes rejects empty inputs");
    check(!kernels::mhc_combine_pre_forward(nullptr, nullptr, 0, 0, 4, nullptr), "pre rejects empty");
    check(!kernels::mhc_post_combine_forward(nullptr, nullptr, nullptr, nullptr, 0, 0, 4, nullptr),
          "post rejects empty");
    check(!kernels::mhc_head_forward(nullptr, nullptr, nullptr, nullptr, 0, 0, 4, 0.f, 0.f, nullptr),
          "head rejects empty");
    check(!kernels::situ_moe_forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0, 0, 0.f, 0.f, 0.f,
                                     nullptr, nullptr, nullptr),
          "moe rejects empty inputs");
    check(!kernels::multimax_forward(nullptr, nullptr, 0, nullptr), "multimax rejects empty inputs");
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s PACK - pure checks only without a pack\n", argv[0]);
        if (failures) return 1;
        std::fprintf(stderr, "ernie55 hc/moe kernel: all checks passed (pure only)\n");
        return 0;
    }

    Pack p;
    std::string err;
    check(open_pack(argv[1], p, err), "open_pack: " + err);
    if (failures) return 1;
    const Geometry& g = p.geo;
    const int H = g.n_embd, hc = g.hc_mult;

    ref::HcWeights hcw;
    check(ref::load_hc(argv[1], p, 0, true, hcw, err), "load_hc: " + err);
    ref::HcWeights hch;
    check(ref::load_hc_head(argv[1], p, hch, err), "load_hc_head: " + err);
    ref::MoeWeights mow;
    check(ref::load_moe(argv[1], p, 1, mow, err), "load_moe: " + err);
    if (failures) return 1;

    // the raw experts blob of layer 1 (moe index 0), straight from the pack file
    std::vector<unsigned char> blob;
    {
        const ExpertRow& row = p.experts.at(0);
        blob.resize((size_t) g.n_expert * row.blob_bytes);
        std::ifstream f(argv[1], std::ios::binary);
        f.seekg((std::streamoff) (p.experts_range.offset + row.offset));
        f.read((char*) blob.data(), (std::streamsize) blob.size());
        check((bool) f, "experts blob read");
        if (failures) return 1;
    }

    const int T = 8;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> streams((size_t) T * hc * H);
    for (float& v : streams) v = nd(rng);

    // ---- mHC mixes / combines / head
    std::vector<float> pre((size_t) T * hc), post((size_t) T * hc), comb((size_t) T * hc * hc);
    bool ran = kernels::mhc_mixes_forward(streams.data(), hcw.fn.w.data(), hcw.scale.data(),
                                          hcw.base.data(), T, H, hc, (2 + hc) * hc, g.rms_eps, g.hc_eps,
                                          g.hc_sinkhorn, pre.data(), post.data(), comb.data());
    check(ran, "mhc_mixes_forward ran");
    std::vector<float> hcin((size_t) T * H), hcout((size_t) T * hc * H), head((size_t) T * H);
    ran = kernels::mhc_combine_pre_forward(streams.data(), pre.data(), T, H, hc, hcin.data()) && ran;
    ran = kernels::mhc_post_combine_forward(hcin.data(), streams.data(), post.data(), comb.data(), T, H, hc,
                                            hcout.data()) &&
          ran;
    ran = kernels::mhc_head_forward(streams.data(), hch.fn.w.data(), hch.scale.data(), hch.base.data(), T,
                                    H, hc, g.rms_eps, g.hc_eps, head.data()) &&
          ran;
    check(ran, "mhc combine/head kernels ran");

    // ---- latent MoE
    std::vector<float> x((size_t) T * H);
    for (float& v : x) v = nd(rng);
    const size_t per = (size_t) 2 * g.latent + g.n_ff_exp + 2 * g.n_expert;
    std::vector<float> scratch((size_t) T * per);
    std::vector<int> sel((size_t) T * g.n_used);
    std::vector<float> moe((size_t) T * H);
    ran = kernels::situ_moe_forward(x.data(), mow.gate_inp.w.data(), mow.probs_b.data(),
                                    mow.exp_scale.data(), mow.latent_down.w.data(), mow.latent_norm.data(),
                                    mow.latent_up.w.data(), mow.sh_gate.w.data(), mow.sh_up.w.data(),
                                    mow.sh_down.w.data(), blob.data(), p.experts[0].blob_bytes, T, H,
                                    g.n_expert, g.n_used, g.latent, g.n_ff_exp, g.situ_beta,
                                    g.situ_linear_beta, g.rms_eps, scratch.data(), sel.data(), moe.data());
    check(ran, "situ_moe_forward ran");

    // ---- MultiMax
    const int V = 1024;
    std::vector<float> logits(V);
    for (float& v : logits) v = nd(rng) * 8.f;
    std::vector<float> lout(V);
    ran = kernels::multimax_forward(logits.data(), g.multimax.data(), V, lout.data()) && ran;
    check(ran, "multimax_forward ran");
    std::fprintf(stderr, "path: %s\n",
                 kernels::mhc_kernels_are_cuda() && kernels::moe_kernels_are_cuda() ? "cuda"
                                                                                  : "cpu fallback");
    if (failures) return 1;

    double max_pre = 0, max_post = 0, max_comb = 0, max_in = 0, max_out = 0, max_head = 0, max_moe = 0,
           max_mm = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<ref::Vec> st(hc, ref::Vec(H));
        for (int s = 0; s < hc; ++s)
            std::memcpy(st[s].data(), streams.data() + ((size_t) t * hc + s) * H, 4 * H);
        const ref::HcMixes mx = ref::hc_mixes(g, hcw, st);
        for (int i = 0; i < hc; ++i) {
            max_pre = std::max(max_pre, (double) std::fabs(pre[(size_t) t * hc + i] - mx.pre[i]));
            max_post = std::max(max_post, (double) std::fabs(post[(size_t) t * hc + i] - mx.post[i]));
        }
        for (int i = 0; i < hc * hc; ++i)
            max_comb = std::max(max_comb, (double) std::fabs(comb[(size_t) t * hc * hc + i] - mx.comb[i]));
        const ref::Vec win = ref::hc_combine_pre(st, mx.pre);
        const std::vector<ref::Vec> wout = ref::hc_post_combine(win, st, mx.post, mx.comb);
        const ref::Vec wh = ref::hc_head(g, hch, st);
        for (int d = 0; d < H; ++d) {
            max_in = std::max(max_in, (double) std::fabs(hcin[(size_t) t * H + d] - win[d]));
            max_head = std::max(max_head, (double) std::fabs(head[(size_t) t * H + d] - wh[d]));
            for (int s = 0; s < hc; ++s)
                max_out = std::max(max_out,
                                   (double) std::fabs(hcout[((size_t) t * hc + s) * H + d] - wout[s][d]));
        }
        ref::Vec xt(H);
        std::memcpy(xt.data(), x.data() + (size_t) t * H, 4 * H);
        const ref::Vec wy = ref::moe_forward(g, argv[1], p, 0, mow, xt, err);
        check(err.empty(), "ref moe in the comparison: " + err);
        for (int d = 0; d < H; ++d) {
            const double e2 = wy[d];
            max_moe = std::max(max_moe, std::fabs((double) moe[(size_t) t * H + d] - e2) / (1.0 + std::fabs(e2)));
        }
    }
    const ref::Vec wmm = ref::multimax(g, ref::Vec(logits.begin(), logits.end()));
    for (int i = 0; i < V; ++i)
        max_mm = std::max(max_mm, (double) std::fabs(lout[i] - wmm[i]) / (1.0 + std::fabs((double) wmm[i])));

    std::fprintf(stderr,
                 "kernels vs ref max abs |diff|: pre %.3g  post %.3g  comb %.3g  in %.3g  out %.3g  head %.3g\n",
                 max_pre, max_post, max_comb, max_in, max_out, max_head);
    std::fprintf(stderr, "kernels vs ref max rel |diff|: moe %.3g  multimax %.3g\n", max_moe, max_mm);
    check(max_pre < 1e-5 && max_post < 1e-5 && max_comb < 1e-5, "mixes kernel matches the CPU reference");
    check(max_in < 1e-5 && max_out < 1e-5 && max_head < 1e-5, "combine/head kernels match the CPU reference");
    // the MoE chains ~6 float32-stored stages (probs, weights, routed, act, acc, normed) with cancellation
    // in the latent sums; the reference itself sits ~1e-4 from the float64 numpy oracle on this fixture, so
    // the kernel parity bound is 1e-4, not the attention kernels' 1e-5
    check(max_moe < 1e-4, "moe kernel matches the CPU reference");
    check(max_mm < 1e-5, "multimax kernel matches the CPU reference");

    if (failures) {
        std::fprintf(stderr, "ernie55 hc/moe kernel: %d check(s) failed\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ernie55 hc/moe kernel: all checks passed\n");
    return 0;
}
