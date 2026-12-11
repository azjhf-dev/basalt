// src/models/ernie55/dspark_ref.cpp - see dspark_ref.hpp.
#include "models/ernie55/dspark_ref.hpp"

#include "basalt/artifact/dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace basalt::models::ernie55::ref {

namespace {

// Shared one-liners, copies of ref.cpp's anonymous-namespace helpers (the reference accumulates in double).
Vec matvec(const Mat& m, const float* x) {
    Vec out(m.rows, 0.f);
    for (int r = 0; r < m.rows; ++r) {
        const float* w = m.row(r);
        double acc = 0.0;
        for (int c = 0; c < m.cols; ++c) acc += (double) w[c] * x[c];
        out[r] = (float) acc;
    }
    return out;
}

float dot(const float* a, const float* b, int n) {
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) a[i] * b[i];
    return (float) acc;
}

void rmsnorm_inplace(Vec& x, const Vec* w, float eps) {
    double ss = 0.0;
    for (float v : x) ss += (double) v * v;
    const float inv = 1.f / (float) std::sqrt(ss / x.size() + eps);
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * inv * (w ? (*w)[i] : 1.f);
}

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

Vec softmax_with_sink(const Vec& scores, float sink) {
    float mx = sink;
    for (float s : scores) mx = std::max(mx, s);
    double den = std::exp((double) sink - mx);
    Vec out(scores.size());
    for (size_t i = 0; i < scores.size(); ++i) {
        out[i] = (float) std::exp((double) scores[i] - mx);
        den += out[i];
    }
    for (float& v : out) v = (float) (v / den);
    return out;
}

// e2m1 nibble values, doubled (basalt::kvalues_fp4); the raw checkpoint scale is 2^(s - 127), so the
// doubled table with 2^(s - 128) matches the repacked experts section exactly.
float mxfp4_value(uint8_t nib, uint8_t scale) {
    return (float) basalt::kvalues_fp4[nib] * std::exp2f((float) scale - 128.f);
}

// FP8 E4M3 (bias 7; 0x7F is NaN, never produced by a checkpoint).
float e4m3_to_f32(uint8_t v) {
    const int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
    const float val = e == 0 ? std::exp2f(-6.f) * (m / 8.f) : std::exp2f((float) e - 7.f) * (1 + m / 8.f);
    return s ? -val : val;
}

bool read_raw(const Pack& p, const DsparkTensor& t, std::vector<uint8_t>& out, std::string& err) {
    if (t.offset + t.bytes > p.dspark_raw.bytes) {
        err = t.name + " lies past dspark/raw";
        return false;
    }
    std::ifstream f(p.dspark_raw.path, std::ios::binary);
    if (!f) {
        err = "cannot open " + p.dspark_raw.path;
        return false;
    }
    f.seekg((std::streamoff) (p.dspark_raw.offset + t.offset));
    out.resize((size_t) t.bytes);
    f.read((char*) out.data(), (std::streamsize) out.size());
    if (!f) {
        err = "short read on " + t.name;
        return false;
    }
    return true;
}

}  // namespace

bool draw_vec(const Pack& p, const DsparkTensor& t, Vec& out, std::string& err) {
    if (t.shape.size() != 1) {
        err = t.name + " is not 1D";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!read_raw(p, t, raw, err)) return false;
    const size_t n = (size_t) t.shape[0];
    out.resize(n);
    if (t.dtype == "BF16") {
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32((uint16_t) (raw[2 * i] | raw[2 * i + 1] << 8));
    } else if (t.dtype == "F32") {
        std::memcpy(out.data(), raw.data(), n * 4);
    } else {
        err = t.name + ": draw_vec does not cover " + t.dtype;
        return false;
    }
    return true;
}

bool draw_mat(const Pack& p, const DsparkTensor& t, Mat& out, std::string& err) {
    if (t.shape.size() != 2) {
        err = t.name + " is not 2D";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!read_raw(p, t, raw, err)) return false;
    out.rows = (int) t.shape[0];
    out.cols = (int) t.shape[1];
    const size_t n = (size_t) out.rows * out.cols;
    out.w.resize(n);
    if (t.dtype == "BF16") {
        for (size_t i = 0; i < n; ++i) out.w[i] = bf16_to_f32((uint16_t) (raw[2 * i] | raw[2 * i + 1] << 8));
    } else if (t.dtype == "F32") {
        std::memcpy(out.w.data(), raw.data(), n * 4);
    } else {
        err = t.name + ": draw_mat does not cover " + t.dtype;
        return false;
    }
    return true;
}

bool draw_mat_fp8(const Pack& p, const DsparkTensor& codes, const DsparkTensor& scales, Mat& out,
                  std::string& err) {
    std::vector<uint8_t> c, s;
    if (!read_raw(p, codes, c, err) || !read_raw(p, scales, s, err)) return false;
    const int rows = (int) codes.shape[0], cols = (int) codes.shape[1];
    const int br = (rows + 127) / 128, bc = (cols + 127) / 128;
    if ((int) scales.shape[0] != br || (int) scales.shape[1] != bc) {
        err = scales.name + " grid does not match " + codes.name;
        return false;
    }
    out.rows = rows;
    out.cols = cols;
    out.w.resize((size_t) rows * cols);
    for (int r = 0; r < rows; ++r)
        for (int col = 0; col < cols; ++col) {
            float sc;
            std::memcpy(&sc, s.data() + ((size_t) (r / 128) * bc + col / 128) * 4, 4);
            out.w[(size_t) r * cols + col] = e4m3_to_f32(c[(size_t) r * cols + col]) * sc;
        }
    return true;
}

bool draw_mxfp4(const Pack& p, const DsparkTensor& codes, const DsparkTensor& scales, Mat& out,
                std::string& err) {
    std::vector<uint8_t> c, s;
    if (!read_raw(p, codes, c, err) || !read_raw(p, scales, s, err)) return false;
    const int rows = (int) codes.shape[0], cols = (int) codes.shape[1] * 2;
    out.rows = rows;
    out.cols = cols;
    out.w.resize((size_t) rows * cols);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < cols / 32; ++b) {
            const uint8_t sc = s[(size_t) r * (cols / 32) + b];
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = c[(size_t) r * (cols / 2) + b * 16 + i];
                out.w[(size_t) r * cols + b * 32 + 2 * i] = mxfp4_value(byte & 15, sc);
                out.w[(size_t) r * cols + b * 32 + 2 * i + 1] = mxfp4_value(byte >> 4, sc);
            }
        }
    return true;
}

namespace {

const DsparkTensor* need(const DsparkStage& st, const std::string& suffix, std::string& err) {
    const DsparkTensor* t = st.find(suffix);
    if (!t) err = "model.mtp." + std::to_string(st.index) + "." + suffix + " is missing";
    return t;
}

bool draw_pair(const Pack& p, const DsparkStage& st, const std::string& suffix, Mat& out,
               std::string& err) {
    // an FP8 linear and its scale grid (the checkpoint's two suffix styles)
    const DsparkTensor* w = need(st, suffix, err);
    if (!w) return false;
    const DsparkTensor* sc = st.find(suffix + ".weight_scale_inv");
    if (!sc) sc = st.find(suffix + "_scale_inv");
    if (!sc) {
        err = w->name + " has no scale grid";
        return false;
    }
    return draw_mat_fp8(p, *w, *sc, out, err);
}

}  // namespace

bool load_dstage_attn(const Pack& p, const DsparkStage& st, DstageAttn& w, std::string& err) {
    if (!draw_pair(p, st, "self_attn.linear_q_down_proj.weight", w.q_a, err) ||
        !draw_pair(p, st, "self_attn.linear_q_up_proj.weight", w.q_b, err) ||
        !draw_pair(p, st, "self_attn.linear_kv_proj.weight", w.kv, err) ||
        !draw_pair(p, st, "self_attn.linear_o_group_proj", w.o_a, err) ||
        !draw_pair(p, st, "self_attn.o_proj.weight", w.o_b, err) ||
        !draw_pair(p, st, "self_attn.gate_proj.weight", w.gate, err) ||
        !draw_vec(p, *need(st, "self_attn.q_layernorm.weight", err), w.q_norm, err) ||
        !draw_vec(p, *need(st, "self_attn.kv_layernorm.weight", err), w.kv_norm, err) ||
        !draw_vec(p, *need(st, "self_attn.core_attention.attn_sink", err), w.sinks, err))
        return false;
    // the VHA head mix, folded as the converter folds the trunk's: m = I + V U^T
    Mat U, V;
    if (!draw_mat(p, *need(st, "self_attn.vha_postmix_U", err), U, err) ||
        !draw_mat(p, *need(st, "self_attn.vha_postmix_V", err), V, err))
        return false;
    const int nh = U.rows;
    if (V.rows != nh || U.cols != V.cols) {
        err = "vha_postmix_U/V shapes disagree";
        return false;
    }
    w.vha.assign((size_t) nh * nh, 0.f);
    for (int h = 0; h < nh; ++h) {
        w.vha[(size_t) h * nh + h] = 1.f;
        for (int g2 = 0; g2 < nh; ++g2)
            for (int k = 0; k < (int) U.cols; ++k)
                w.vha[(size_t) h * nh + g2] += V.w[(size_t) h * V.cols + k] * U.w[(size_t) g2 * U.cols + k];
    }
    return true;
}

bool load_dstage_moe(const Pack& p, const DsparkStage& st, DstageMoe& w, std::string& err) {
    Mat g0, g1;
    if (!draw_mat(p, *need(st, "block_sparse_moe.gate.weight", err), g0, err) ||
        !draw_mat(p, *need(st, "block_sparse_moe.gate.weight_1", err), g1, err) ||
        !draw_vec(p, *need(st, "block_sparse_moe.e_score_correction_bias", err), w.probs_b, err) ||
        !draw_vec(p, *need(st, "block_sparse_moe.gate.routed_scaling_factor_param", err), w.exp_scale,
                  err) ||
        !draw_pair(p, st, "block_sparse_moe.fc1_latent_proj.weight", w.latent_down, err) ||
        !draw_vec(p, *need(st, "block_sparse_moe.latent_norm.weight", err), w.latent_norm, err) ||
        !draw_pair(p, st, "block_sparse_moe.fc2_latent_proj.weight", w.latent_up, err) ||
        !draw_pair(p, st, "block_sparse_moe.shared_experts.w1.weight", w.sh_gate, err) ||
        !draw_pair(p, st, "block_sparse_moe.shared_experts.w3.weight", w.sh_up, err) ||
        !draw_pair(p, st, "block_sparse_moe.shared_experts.w2.weight", w.sh_down, err))
        return false;
    if (g0.rows != g1.rows || g0.cols != g1.cols) {
        err = "gate.weight and gate.weight_1 shapes disagree";
        return false;
    }
    w.gate_inp.rows = 2 * g0.rows;
    w.gate_inp.cols = g0.cols;
    w.gate_inp.w = g0.w;
    w.gate_inp.w.insert(w.gate_inp.w.end(), g1.w.begin(), g1.w.end());
    return true;
}

std::vector<Vec> dstage_attn_impl(const Geometry& g, const DstageAttn& w, const std::vector<Vec>& x,
                                  int64_t pos0, bool causal, const DstageRing* ring = nullptr) {
    const int nh = g.n_head, hd = g.head_dim, og = g.o_groups, ol = g.o_lora, rot = g.rope_dim;
    const int off = hd - rot;
    const float eps = g.rms_eps, scale = 1.f / std::sqrt((float) hd);
    RopeParams rp;
    rp.rot = rot;
    rp.base = g.comp_rope_base;   // the draft stage mirrors the HCA layers' rope (assumption, documented)
    rp.freq_scale = 1.f / g.yarn_factor;
    rp.n_ctx_orig = g.yarn_orig_ctx;
    rp.beta_fast = g.yarn_beta_fast;
    rp.beta_slow = g.yarn_beta_slow;
    const int T = (int) x.size();
    std::vector<Vec> qr(T), kv(T);
    Vec q((size_t) T * nh * hd);
    for (int t = 0; t < T; ++t) {
        qr[t] = matvec(w.q_a, x[t].data());
        rmsnorm_inplace(qr[t], &w.q_norm, eps);
        Vec qf = matvec(w.q_b, qr[t].data());
        for (int h = 0; h < nh; ++h) {
            Vec qhv(qf.begin() + (size_t) h * hd, qf.begin() + (size_t) (h + 1) * hd);
            rmsnorm_inplace(qhv, nullptr, eps);
            std::copy(qhv.begin(), qhv.end(), q.begin() + ((size_t) t * nh + h) * hd);
            rope_inplace(q.data(), ((size_t) t * nh + h) * hd + off, pos0 + t, rp);
        }
        kv[t] = matvec(w.kv, x[t].data());
        rmsnorm_inplace(kv[t], &w.kv_norm, eps);
        rope_inplace(kv[t].data(), off, pos0 + t, rp);
    }
    std::vector<Vec> out(T, Vec(g.n_embd, 0.f));
    for (int t = 0; t < T; ++t) {
        // causal: the sliding window up to t. block-uniform (the grounded draft semantics): every live
        // ring entry plus every block key. No window cut on the ring: its capacity enforces recency.
        const int j0 = causal ? std::max(0, t - g.window + 1) : 0;
        const int j1 = causal ? t : T - 1;
        std::vector<const float*> keys;
        if (!causal && ring != nullptr)
            for (int s = 0; s < ring->slots; ++s)
                if (ring->pos[s] >= 0) keys.push_back(ring->lat + (size_t) s * hd);
        for (int j = j0; j <= j1; ++j) keys.push_back(kv[j].data());
        std::vector<Vec> heads(nh, Vec(hd, 0.f));
        for (int h = 0; h < nh; ++h) {
            Vec scores(keys.size());
            for (size_t k = 0; k < keys.size(); ++k)
                scores[k] = dot(q.data() + ((size_t) t * nh + h) * hd, keys[k], hd) * scale;
            const Vec pr = softmax_with_sink(scores, w.sinks[h]);
            for (size_t k = 0; k < keys.size(); ++k)
                for (int d = 0; d < hd; ++d) heads[h][d] += pr[k] * keys[k][d];
            rope_back_inplace(heads[h].data(), off, pos0 + t, rp);
        }
        // VHA postmix: out[h] = sum_g vha[h*nh+g] * heads[g], per dim
        {
            std::vector<Vec> mixed(nh, Vec(hd, 0.f));
            for (int h = 0; h < nh; ++h)
                for (int g2 = 0; g2 < nh; ++g2) {
                    const float m = w.vha[(size_t) h * nh + g2];
                    for (int d = 0; d < hd; ++d) mixed[h][d] += m * heads[g2][d];
                }
            heads.swap(mixed);
        }
        const Vec gatev = matvec(w.gate, qr[t].data());
        Vec oa((size_t) og * ol, 0.f);
        for (int gg = 0; gg < og; ++gg) {
            const float* sl = nullptr;
            Vec flat((size_t) (nh / og) * hd);
            for (int h = gg * (nh / og); h < (gg + 1) * (nh / og); ++h)
                std::copy(heads[h].begin(), heads[h].end(),
                          flat.begin() + (size_t) (h - gg * (nh / og)) * hd);
            sl = flat.data();
            for (int r = 0; r < ol; ++r) {
                const float v = dot(w.o_a.row(gg * ol + r), sl, (int) flat.size());
                oa[(size_t) gg * ol + r] = v * sigmoid(gatev[(size_t) gg * ol + r]);
            }
        }
        out[t] = matvec(w.o_b, oa.data());
    }
    return out;
}

std::vector<Vec> dstage_attn(const Geometry& g, const DstageAttn& w, const std::vector<Vec>& x,
                             int64_t pos0) {
    return dstage_attn_impl(g, w, x, pos0, true);
}

std::vector<Vec> dstage_attn_block(const Geometry& g, const DstageAttn& w, const std::vector<Vec>& x,
                                   int64_t pos0) {
    return dstage_attn_impl(g, w, x, pos0, false);
}

std::vector<Vec> dstage_attn_windowed(const Geometry& g, const DstageAttn& w, const std::vector<Vec>& x,
                                      int64_t pos0, const DstageRing& ring) {
    return dstage_attn_impl(g, w, x, pos0, false, &ring);
}

Vec dstage_moe(const Pack& p, const Geometry& g, const DsparkStage& st, const DstageMoe& w, const Vec& x,
               std::string& err) {
    const int ne = g.n_expert;
    Vec probs(ne);
    for (int e = 0; e < ne; ++e) {
        probs[e] = sigmoid(dot(w.gate_inp.row(e), x.data(), g.n_embd)) +
                   sigmoid(dot(w.gate_inp.row(ne + e), x.data(), g.n_embd));
    }
    std::vector<int> idx(ne);
    for (int e = 0; e < ne; ++e) idx[e] = e;
    std::stable_sort(idx.begin(), idx.end(),
                     [&](int a, int b) { return probs[a] + w.probs_b[a] > probs[b] + w.probs_b[b]; });
    idx.resize(g.n_used);
    double w_sum = 0.0;
    for (int e : idx) w_sum += probs[e];
    w_sum = std::max(w_sum, 1e-20);

    const Vec routed = matvec(w.latent_down, x.data());
    Vec acc(g.latent, 0.f);
    for (int e : idx) {
        Mat w1, w3, w2;
        const std::string base = "block_sparse_moe.experts." + std::to_string(e) + ".";
        const DsparkTensor *c, *s;
        if (!(c = st.find(base + "w1.weight")) || !(s = st.find(base + "w1.weight_scale_inv")) ||
            !draw_mxfp4(p, *c, *s, w1, err) ||
            !(c = st.find(base + "w3.weight")) || !(s = st.find(base + "w3.weight_scale_inv")) ||
            !draw_mxfp4(p, *c, *s, w3, err) ||
            !(c = st.find(base + "w2.weight")) || !(s = st.find(base + "w2.weight_scale_inv")) ||
            !draw_mxfp4(p, *c, *s, w2, err)) {
            if (err.empty()) err = "model.mtp." + std::to_string(st.index) + "." + base + "* is incomplete";
            return {};
        }
        const Vec g1 = matvec(w1, routed.data());
        const Vec u = matvec(w3, routed.data());
        Vec act(g.n_ff_exp);
        for (int i = 0; i < g.n_ff_exp; ++i)
            act[i] = situ_gate(g1[i], g.situ_beta) * situ_up(u[i], g.situ_linear_beta);
        const Vec y = matvec(w2, act.data());
        const float we = (float) (probs[e] * w.exp_scale[e] / w_sum);
        for (int d = 0; d < g.latent; ++d) acc[d] += we * y[d];
    }
    rmsnorm_inplace(acc, &w.latent_norm, g.rms_eps);
    Vec out = matvec(w.latent_up, acc.data());

    const Vec sg = matvec(w.sh_gate, x.data());
    const Vec su = matvec(w.sh_up, x.data());
    Vec act(g.n_ff_exp);
    for (int i = 0; i < g.n_ff_exp; ++i)
        act[i] = situ_gate(sg[i], g.situ_beta) * situ_up(su[i], g.situ_linear_beta);
    const Vec sh = matvec(w.sh_down, act.data());
    for (size_t d = 0; d < out.size(); ++d) out[d] += sh[d];
    return out;
}

// ------------------------------------------------------------ the draft chain tail

bool load_dchain_heads(const Pack& p, const Dspark& d, DchainHeads& w, std::string& err) {
    Mat conf;
    if (!draw_mat(p, d.heads.markov_w1, w.markov_w1, err) ||
        !draw_mat(p, d.heads.markov_w2, w.markov_w2, err) ||
        !draw_mat(p, d.heads.confidence_proj, conf, err) ||  // [1, H + R]
        !draw_mat_fp8(p, d.heads.feature_proj, d.heads.feature_proj_scale, w.feature_proj, err) ||
        !draw_vec(p, d.heads.feature_norm, w.feature_norm, err))
        return false;
    w.conf_proj = std::move(conf.w);
    return true;
}

Vec feature_fold(const Geometry& g, const DchainHeads& w, const Vec& feats) {
    Vec out = matvec(w.feature_proj, feats.data());
    rmsnorm_inplace(out, &w.feature_norm, g.rms_eps);
    return out;
}

namespace {

// One stage's hyper-connection weights from the raw tensors: mapping_proj stored [4H, n_mix] (the
// official layout), transposed to the compute layout [n_mix][4H]; scale = cat(alpha_pre/post/res).
bool load_hc_raw(const Pack& p, const DsparkStage& st, const std::string& prefix, HcWeights& w,
                 std::string& err) {
    Mat mp;
    Vec pre, post, res;
    if (!draw_mat(p, *need(st, prefix + ".mapping_proj.weight", err), mp, err) ||
        !draw_vec(p, *need(st, prefix + ".alpha_pre", err), pre, err) ||
        !draw_vec(p, *need(st, prefix + ".alpha_post", err), post, err) ||
        !draw_vec(p, *need(st, prefix + ".alpha_res", err), res, err) ||
        !draw_vec(p, *need(st, prefix + ".bias", err), w.base, err))
        return false;
    const int n_mix = mp.cols, dim = mp.rows;
    w.fn.rows = n_mix;
    w.fn.cols = dim;
    w.fn.w.resize((size_t) n_mix * dim);
    for (int r = 0; r < n_mix; ++r)
        for (int c = 0; c < dim; ++c) w.fn.w[(size_t) r * dim + c] = mp.w[(size_t) c * n_mix + r];
    w.scale = {pre[0], post[0], res[0]};
    return true;
}

}  // namespace

bool load_dstage_block(const Pack& p, const DsparkStage& st, DstageBlock& w, std::string& err) {
    return load_dstage_attn(p, st, w.attn, err) && load_dstage_moe(p, st, w.moe, err) &&
           draw_vec(p, *need(st, "input_layernorm.weight", err), w.attn_norm, err) &&
           draw_vec(p, *need(st, "post_attention_layernorm.weight", err), w.ffn_norm, err) &&
           load_hc_raw(p, st, "self_attention_hyper_connection", w.hc_attn, err) &&
           load_hc_raw(p, st, "mlp_hyper_connection", w.hc_ffn, err);
}

bool load_dloop_heads(const Pack& p, const Dspark& d, DloopWeights& w, std::string& err) {
    Mat fn;  // [4H, 4] stored [in, out], like the trunk's hc_head_fn
    if (!draw_mat(p, d.heads.hc_fn, fn, err) || !draw_vec(p, d.heads.hc_scale, w.hc_head.scale, err) ||
        !draw_vec(p, d.heads.hc_base, w.hc_head.base, err) ||
        !draw_vec(p, d.heads.norm, w.norm, err) || !load_dchain_heads(p, d, w.chain, err))
        return false;
    const int n_mix = fn.cols, dim = fn.rows;
    w.hc_head.fn.rows = n_mix;
    w.hc_head.fn.cols = dim;
    w.hc_head.fn.w.resize((size_t) n_mix * dim);
    for (int r = 0; r < n_mix; ++r)
        for (int c = 0; c < dim; ++c)
            w.hc_head.fn.w[(size_t) r * dim + c] = fn.w[(size_t) c * n_mix + r];
    return true;
}

DloopResult dstage_loop(const Pack& p, const Geometry& g, const Dspark& d, const DloopWeights& w,
                        const Mat& tok_embd, const Mat& lm_head, int32_t anchor, int64_t pos0,
                        std::string& err, const DstageRing* rings) {
    const int B = g.dspark_block, H = g.n_embd, hc = g.hc_mult, V = g.n_vocab;
    DloopResult r;
    // block input: [anchor, noise x (B-1)] through the target embeddings, repeated to the hc streams
    std::vector<std::vector<Vec>> streams(B);
    for (int t = 0; t < B; ++t) {
        const int32_t tok = t == 0 ? anchor : g.dspark_noise_token;
        if (tok < 0 || tok >= tok_embd.rows) {
            err = "draft block token id out of range";
            return r;
        }
        Vec e(tok_embd.row(tok), tok_embd.row(tok) + H);
        streams[t].assign(hc, e);
    }
    std::vector<Vec> x(B), y(B);
    for (size_t s = 0; s < w.stages.size(); ++s) {
        const DstageBlock& sb = w.stages[s];
        std::vector<HcMixes> m(B);
        for (int t = 0; t < B; ++t) {
            m[t] = hc_mixes(g, sb.hc_attn, streams[t]);
            x[t] = hc_combine_pre(streams[t], m[t].pre);
            rmsnorm_inplace(x[t], &sb.attn_norm, g.rms_eps);
        }
        y = rings != nullptr ? dstage_attn_windowed(g, sb.attn, x, pos0, rings[s])
                             : dstage_attn_block(g, sb.attn, x, pos0);
        for (int t = 0; t < B; ++t) streams[t] = hc_post_combine(y[t], streams[t], m[t].post, m[t].comb);
        for (int t = 0; t < B; ++t) {
            m[t] = hc_mixes(g, sb.hc_ffn, streams[t]);
            x[t] = hc_combine_pre(streams[t], m[t].pre);
            rmsnorm_inplace(x[t], &sb.ffn_norm, g.rms_eps);
        }
        for (int t = 0; t < B; ++t) {
            y[t] = dstage_moe(p, g, d.stages[s], sb.moe, x[t], err);
            if (y[t].empty()) return r;
        }
        for (int t = 0; t < B; ++t) streams[t] = hc_post_combine(y[t], streams[t], m[t].post, m[t].comb);
    }
    Vec hidden_flat, base_flat;
    for (int t = 0; t < B; ++t) {
        Vec h = hc_head(g, w.hc_head, streams[t]);
        rmsnorm_inplace(h, &w.norm, g.rms_eps);
        r.hidden.push_back(h);
        const Vec lg = matvec(lm_head, h.data());
        hidden_flat.insert(hidden_flat.end(), h.begin(), h.end());
        base_flat.insert(base_flat.end(), lg.begin(), lg.end());
    }
    r.logits.rows = V;
    r.logits.cols = B;
    r.logits.w = base_flat;
    r.chain = dstage_chain(g, w.chain, hidden_flat, base_flat, anchor);
    return r;
}

DchainResult dstage_chain(const Geometry& g, const DchainHeads& w, const Vec& hidden, const Vec& base,
                          int32_t anchor) {
    const int64_t H = g.n_embd, V = g.n_vocab, R = g.dspark_markov_rank;
    const int64_t B = (int64_t) base.size() / V;
    DchainResult r;
    r.logits.rows = (int) V;
    r.logits.cols = (int) B;
    r.logits.w.resize(base.size());
    r.conf.resize(B);
    int32_t prev = anchor;
    std::vector<float> feat((size_t) H + R);
    for (int64_t i = 0; i < B; ++i) {
        // m = markov_w1[:, prev]  (column prev of the [R, V] bottleneck)
        Vec m(R);
        for (int64_t k = 0; k < R; ++k) m[k] = w.markov_w1.w[(size_t) k * V + prev];
        const Vec bias = matvec(w.markov_w2, m.data());
        Vec col(V);
        for (int64_t v = 0; v < V; ++v) col[v] = base[(size_t) i * V + v] + bias[v];
        // conf_i = sigmoid(conf_proj . [hidden_i; m])
        std::memcpy(feat.data(), hidden.data() + (size_t) i * H, (size_t) H * sizeof(float));
        std::memcpy(feat.data() + H, m.data(), (size_t) R * sizeof(float));
        r.conf[i] = sigmoid(dot(w.conf_proj.data(), feat.data(), (int) feat.size()));
        // multimax with masked_fill semantics: multimax(clamp(x, +-1e30)) + (x - clamp(x))
        Vec clamped(V);
        for (int64_t v = 0; v < V; ++v) clamped[v] = std::min(1e30f, std::max(-1e30f, col[v]));
        Vec mm = multimax(g, clamped);
        int32_t arg = 0;
        for (int64_t v = 0; v < V; ++v) {
            const float val = mm[v] + (col[v] - clamped[v]);
            r.logits.w[(size_t) i * V + v] = val;
            if (val > r.logits.w[(size_t) i * V + arg]) arg = (int32_t) v;
        }
        if (i + 1 < B) {
            prev = arg;
            r.drafted.push_back(arg);
        }
    }
    return r;
}

}  // namespace basalt::models::ernie55::ref
