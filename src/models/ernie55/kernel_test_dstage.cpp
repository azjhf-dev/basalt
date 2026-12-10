// src/models/ernie55/kernel_test_dstage.cpp - parity between the draft stage's windowed-attention kernel
// and the CPU reference. Loads a converted tiny pack (argv[1]), prepares the attention inputs the way
// ref::dstage_attn_impl does (q/kv/qr projections, norms, rope) and builds a latent ring through the
// inject path, runs kernels::dstage_attention_forward (GPU on CUDA builds, the identical-math CPU
// fallback otherwise) and ref::dstage_attn_windowed, and compares every output element. Also checks the
// empty ring collapses to the block-only reference. Prints which path ran so a GPU box confirms it
// exercised the CUDA kernels.
#include "models/ernie55/dspark_ref.hpp"
#include "models/ernie55/kernels/dstage_attention.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::ernie55;
using basalt::models::ernie55::ref::Mat;
using basalt::models::ernie55::ref::Vec;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

double max_rel_diff(const float* got, const float* want, size_t n) {
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
        const double r = std::fabs((double) got[i] - want[i]) / (1.0 + std::fabs((double) want[i]));
        if (r > worst) worst = r;
    }
    return worst;
}

// the ref pipeline's local ops, mirrored (double accumulation, weighted and weightless rmsnorm)
Vec matvec(const Mat& m, const float* x) {
    Vec out((size_t) m.rows, 0.f);
    for (int r = 0; r < m.rows; ++r) {
        const float* row = m.row(r);
        double acc = 0.0;
        for (int c = 0; c < m.cols; ++c) acc += (double) row[c] * x[c];
        out[(size_t) r] = (float) acc;
    }
    return out;
}

void rmsnorm(Vec& x, const Vec* w, float eps) {
    double ss = 0.0;
    for (float v : x) ss += (double) v * v;
    const float inv = 1.f / (float) std::sqrt(ss / x.size() + eps);
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * inv * (w ? (*w)[i] : 1.f);
}

}  // namespace

int main(int argc, char** argv) {
    kernels::DstageAttnArgs empty{};
    check(!kernels::dstage_attention_forward(empty), "forward rejects empty args");
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s PACK - pure checks only without a pack\n", argv[0]);
        if (failures) return 1;
        std::fprintf(stderr, "ernie55 dstage kernel: all checks passed (pure only)\n");
        return 0;
    }

    Pack p;
    std::string err;
    check(open_pack(argv[1], p, err), "open_pack: " + err);
    Dspark d;
    check(resolve_dspark(p, d, err), "resolve_dspark: " + err);
    if (failures) return 1;
    const Geometry& g = p.geo;
    const int H = g.n_embd, B = g.dspark_block, nh = g.n_head, hd = g.head_dim;

    ref::DchainHeads chain;
    check(ref::load_dchain_heads(p, d, chain, err), "load_dchain_heads: " + err);
    if (failures) return 1;

    std::mt19937 rng(13);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<Vec> x(B, Vec(H));
    for (auto& v : x)
        for (float& f : v) f = nd(rng);

    const int64_t pos0 = 100;
    const int rpos_in[7] = {88, 90, 93, 95, 97, 98, 99};
    std::vector<Vec> feats(7, Vec((size_t) 3 * H));
    for (auto& f : feats)
        for (float& v : f) v = nd(rng);

    ref::RopeParams rp;
    rp.rot = g.rope_dim;
    rp.base = g.comp_rope_base;
    rp.freq_scale = 1.f / g.yarn_factor;
    rp.n_ctx_orig = g.yarn_orig_ctx;
    rp.beta_fast = g.yarn_beta_fast;
    rp.beta_slow = g.yarn_beta_slow;
    const int off = hd - g.rope_dim;

    double worst = 0;
    for (size_t s = 0; s < d.stages.size(); ++s) {
        ref::DstageAttn w;
        check(ref::load_dstage_attn(p, d.stages[s], w, err),
              "load_dstage_attn stage " + std::to_string(s) + ": " + err);
        if (failures) return 1;

        // the ring, through the inject path
        std::vector<float> lat((size_t) g.window * hd, 0.f);
        std::vector<int64_t> pos((size_t) g.window, -1);
        for (int r = 0; r < 7; ++r) {
            const Vec gf = ref::feature_fold(g, chain, feats[(size_t) r]);
            Vec kv = matvec(w.kv, gf.data());
            rmsnorm(kv, &w.kv_norm, g.rms_eps);
            ref::rope_inplace(kv.data(), off, rpos_in[r], rp);
            const int slot = rpos_in[r] % g.window;
            std::copy(kv.begin(), kv.end(), lat.begin() + (size_t) slot * hd);
            pos[(size_t) slot] = rpos_in[r];
        }

        // prepared q/kv/qr, the ref pipeline's exact sequence
        std::vector<float> q((size_t) B * nh * hd), kv((size_t) B * hd), qr((size_t) B * g.q_lora);
        for (int t = 0; t < B; ++t) {
            Vec qrt = matvec(w.q_a, x[t].data());
            rmsnorm(qrt, &w.q_norm, g.rms_eps);
            std::copy(qrt.begin(), qrt.end(), qr.begin() + (size_t) t * g.q_lora);
            const Vec qf = matvec(w.q_b, qrt.data());
            for (int h = 0; h < nh; ++h) {
                Vec qhv(qf.begin() + (size_t) h * hd, qf.begin() + (size_t) (h + 1) * hd);
                rmsnorm(qhv, nullptr, g.rms_eps);
                std::copy(qhv.begin(), qhv.end(), q.begin() + ((size_t) t * nh + h) * hd);
                ref::rope_inplace(q.data(), ((size_t) t * nh + h) * hd + off, pos0 + t, rp);
            }
            Vec kvt = matvec(w.kv, x[t].data());
            rmsnorm(kvt, &w.kv_norm, g.rms_eps);
            ref::rope_inplace(kvt.data(), off, pos0 + t, rp);
            std::copy(kvt.begin(), kvt.end(), kv.begin() + (size_t) t * hd);
        }

        kernels::DstageAttnArgs a{};
        a.q = q.data();
        a.kv = kv.data();
        a.qr = qr.data();
        a.ring_lat = lat.data();
        a.ring_pos = pos.data();
        a.slots = g.window;
        a.sinks = w.sinks.data();
        a.vha = w.vha.data();
        a.gate = w.gate.w.data();
        a.o_a = w.o_a.w.data();
        a.o_b = w.o_b.w.data();
        a.B = B;
        a.nh = nh;
        a.hd = hd;
        a.ql = g.q_lora;
        a.og = g.o_groups;
        a.ol = g.o_lora;
        a.H = H;
        a.rot = g.rope_dim;
        a.rope_base = g.comp_rope_base;
        a.rope_freq_scale = 1.f / g.yarn_factor;
        a.rope_n_ctx_orig = g.yarn_orig_ctx;
        a.rope_beta_fast = g.yarn_beta_fast;
        a.rope_beta_slow = g.yarn_beta_slow;
        a.pos0 = pos0;
        std::vector<float> got((size_t) B * H);
        a.out = got.data();
        check(kernels::dstage_attention_forward(a),
              "dstage_attention_forward stage " + std::to_string(s));

        const ref::DstageRing ring{lat.data(), pos.data(), g.window};
        const std::vector<Vec> want_v = ref::dstage_attn_windowed(g, w, x, pos0, ring);
        std::vector<float> want((size_t) B * H);
        for (int t = 0; t < B; ++t)
            std::copy(want_v[t].begin(), want_v[t].end(), want.begin() + (size_t) t * H);
        const double dr = max_rel_diff(got.data(), want.data(), got.size());
        if (dr > worst) worst = dr;
        check(dr < 1e-4, "kernel vs windowed ref stage " + std::to_string(s) + ", max rel " +
                             std::to_string(dr));

        // empty ring: the windowed kernel collapses to the block-only reference
        std::vector<int64_t> dead((size_t) g.window, -1);
        a.ring_pos = dead.data();
        check(kernels::dstage_attention_forward(a), "empty-ring forward stage " + std::to_string(s));
        const std::vector<Vec> blk = ref::dstage_attn_block(g, w, x, pos0);
        for (int t = 0; t < B; ++t)
            std::copy(blk[t].begin(), blk[t].end(), want.begin() + (size_t) t * H);
        const double db = max_rel_diff(got.data(), want.data(), got.size());
        check(db < 1e-4, "empty ring == block-only ref stage " + std::to_string(s) + ", max rel " +
                             std::to_string(db));
    }

    std::fprintf(stderr, "dstage kernel vs ref max rel |diff|: %.3g (path: %s)\n", worst,
                 kernels::dstage_attention_forward_is_cuda() ? "cuda" : "cpu");
    if (failures) {
        std::fprintf(stderr, "ernie55 dstage kernel: %d check(s) failed\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ernie55 dstage kernel: all checks passed\n");
    return 0;
}
