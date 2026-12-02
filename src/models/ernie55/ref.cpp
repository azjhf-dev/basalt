// src/models/ernie55/ref.cpp - see ref.hpp for the semantics this implements and the assumptions it flags.
#include "models/ernie55/ref.hpp"

#include "basalt/artifact/dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace basalt::models::ernie55::ref {

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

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

void layernorm_inplace(Vec& x, const Vec& w, const Vec& b, float eps) {
    double mean = 0.0;
    for (float v : x) mean += v;
    mean /= x.size();
    double var = 0.0;
    for (float v : x) var += ((double) v - mean) * ((double) v - mean);
    var /= x.size();
    const float inv = 1.f / (float) std::sqrt(var + eps);
    for (size_t i = 0; i < x.size(); ++i) x[i] = ((x[i] - (float) mean) * inv) * w[i] + b[i];
}

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

/// Softmax over `scores` with one extra sink logit that only fattens the denominator (attention sinks).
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

RopeParams hca_rope(const Geometry& g) {
    RopeParams p;
    p.rot = g.rope_dim;
    p.base = g.comp_rope_base;
    p.freq_scale = 1.f / g.yarn_factor;
    p.n_ctx_orig = g.yarn_orig_ctx;
    p.beta_fast = g.yarn_beta_fast;
    p.beta_slow = g.yarn_beta_slow;
    return p;
}

RopeParams plain_rope(const Geometry& g) {
    RopeParams p;
    p.rot = g.rope_dim;
    p.base = g.rope_base;
    return p;
}

/// out[h] = sum_g mix[h*n + g] * in[g] over the head axis, per head_dim element (build_head_mix).
void head_mix(std::vector<Vec>& heads, const Vec& mix) {
    const int n = (int) heads.size();
    std::vector<Vec> out(n, Vec(heads[0].size(), 0.f));
    for (int h = 0; h < n; ++h)
        for (int g2 = 0; g2 < n; ++g2) {
            const float m = mix[h * n + g2];
            for (size_t d = 0; d < heads[h].size(); ++d) out[h][d] += m * heads[g2][d];
        }
    heads.swap(out);
}

bool shape_ok(const Mat& m, int rows, int cols, const std::string& name, std::string& err) {
    if (m.rows != rows || m.cols != cols) {
        err = name + ": shape [" + std::to_string(m.rows) + ", " + std::to_string(m.cols) + "] != [" +
              std::to_string(rows) + ", " + std::to_string(cols) + "] (the pack's meta and shapes disagree)";
        return false;
    }
    return true;
}

bool shape_ok(const Vec& v, int n, const std::string& name, std::string& err) {
    if ((int) v.size() != n) {
        err = name + ": " + std::to_string(v.size()) + " values != " + std::to_string(n);
        return false;
    }
    return true;
}

bool get_mat(const std::string& path, const Pack& p, const std::string& name, Mat& m, std::string& err) {
    const TensorRef* t = p.find(name);
    if (!t) {
        err = "pack has no tensor " + name;
        return false;
    }
    return read_mat(path, *t, m, err);
}

bool get_vec(const std::string& path, const Pack& p, const std::string& name, Vec& v, std::string& err) {
    const TensorRef* t = p.find(name);
    if (!t) {
        err = "pack has no tensor " + name;
        return false;
    }
    return read_vec(path, *t, v, err);
}

}  // namespace

// ------------------------------------------------------------ dequant

float fp16_to_f32(uint16_t h) {
    const int s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    float v;
    if (e == 0) v = (float) std::ldexp(m, -24);
    else if (e == 31) v = m ? std::numeric_limits<float>::quiet_NaN() : kInf;
    else v = (float) std::ldexp(m + 1024, e - 25);
    return s ? -v : v;
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

namespace {

bool read_bytes(const std::string& path, const TensorRef& t, std::vector<char>& buf, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    f.seekg((std::streamoff) t.offset);
    buf.resize(t.bytes);
    f.read(buf.data(), (std::streamsize) t.bytes);
    if (!f) {
        err = "short read on " + t.name;
        return false;
    }
    return true;
}

}  // namespace

bool read_mat(const std::string& path, const TensorRef& t, Mat& out, std::string& err) {
    if (t.shape.size() != 2) {
        err = t.name + ": expected a 2D tensor, ne has " + std::to_string(t.shape.size()) + " dims";
        return false;
    }
    // pack order is fastest-first: ne [in, out] of the checkpoint's [out, in], data row-major [out][in]
    out.cols = (int) t.shape[0];
    out.rows = (int) t.shape[1];
    const size_t n = (size_t) out.rows * out.cols;
    std::vector<char> buf;
    if (!read_bytes(path, t, buf, err)) return false;
    out.w.resize(n);
    if (t.type == kTypeF32) {
        if (t.bytes != 4 * n) {
            err = t.name + ": F32 byte count mismatch";
            return false;
        }
        std::memcpy(out.w.data(), buf.data(), 4 * n);
    } else if (t.type == kTypeBF16) {
        if (t.bytes != 2 * n) {
            err = t.name + ": BF16 byte count mismatch";
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint16_t u;
            std::memcpy(&u, buf.data() + 2 * i, 2);
            out.w[i] = bf16_to_f32(u);
        }
    } else if (t.type == kTypeQ8_0) {
        if (n % 32 || t.bytes != n / 32 * 34) {
            err = t.name + ": Q8_0 byte count mismatch";
            return false;
        }
        for (size_t b = 0; b < n / 32; ++b) {
            uint16_t h;
            std::memcpy(&h, buf.data() + b * 34, 2);
            const float s = fp16_to_f32(h);
            for (int i = 0; i < 32; ++i) out.w[b * 32 + i] = s * (float) (int8_t) buf[b * 34 + 2 + i];
        }
    } else {
        err = t.name + ": ref reader cannot dequantize type " + std::to_string(t.type);
        return false;
    }
    return true;
}

bool read_vec(const std::string& path, const TensorRef& t, Vec& out, std::string& err) {
    Mat m;
    TensorRef one = t;
    if (t.shape.size() == 1) {
        one.shape = {t.shape[0], 1};
    } else if (t.shape.size() == 2 && t.shape[1] == 1) {
        // already [n, 1]
    } else {
        err = t.name + ": expected a vector";
        return false;
    }
    if (!read_mat(path, one, m, err)) return false;
    out = std::move(m.w);
    return true;
}

// ------------------------------------------------------------ rope

float rope_inv_freq(const RopeParams& p, int i) {
    float theta = std::pow(p.base, -2.f * i / p.rot);
    if (p.n_ctx_orig > 0 && p.freq_scale != 1.f) {
        const float pi = 3.14159265358979323846f;
        const float wavelen = 2.f * pi / theta;
        const float low = (float) p.n_ctx_orig / p.beta_fast;    // keep below
        const float high = (float) p.n_ctx_orig / p.beta_slow;   // full scale above
        if (wavelen > high) {
            theta *= p.freq_scale;
        } else if (wavelen >= low) {
            const float smooth = ((float) p.n_ctx_orig / wavelen - p.beta_slow) / (p.beta_fast - p.beta_slow);
            theta = theta * (1.f - smooth) + theta * p.freq_scale * smooth;
        }
    }
    return theta;
}

void rope_inplace(float* x, int off, int64_t pos, const RopeParams& p) {
    for (int i = 0; i < p.rot / 2; ++i) {
        const float a = (float) pos * rope_inv_freq(p, i);
        const float c = std::cos(a), s = std::sin(a);
        float& x0 = x[off + 2 * i];
        float& x1 = x[off + 2 * i + 1];
        const float v0 = x0, v1 = x1;
        x0 = v0 * c - v1 * s;
        x1 = v0 * s + v1 * c;
    }
}

void rope_back_inplace(float* x, int off, int64_t pos, const RopeParams& p) {
    for (int i = 0; i < p.rot / 2; ++i) {
        const float a = (float) pos * rope_inv_freq(p, i);
        const float c = std::cos(a), s = std::sin(a);
        float& x0 = x[off + 2 * i];
        float& x1 = x[off + 2 * i + 1];
        const float v0 = x0, v1 = x1;
        x0 = v0 * c + v1 * s;
        x1 = -v0 * s + v1 * c;
    }
}

void rope_neox_inplace(float* x, int64_t pos, const RopeParams& p) {
    for (int i = 0; i < p.rot / 2; ++i) {
        const float a = (float) pos * rope_inv_freq(p, i);
        const float c = std::cos(a), s = std::sin(a);
        float& x0 = x[i];
        float& x1 = x[i + p.rot / 2];
        const float v0 = x0, v1 = x1;
        x0 = v0 * c - v1 * s;
        x1 = v0 * s + v1 * c;
    }
}

// ------------------------------------------------------------ loaders

bool load_hca(const std::string& path, const Pack& p, int layer, HcaWeights& w, std::string& err) {
    const Geometry& g = p.geo;
    if (!is_hca(g, layer)) {
        err = "layer " + std::to_string(layer) + " is not HCA";
        return false;
    }
    const std::string pre = "blk." + std::to_string(layer) + ".";
    const int nh = g.n_head, hd = g.head_dim, ratio = g.compress_ratio[layer];
    const int og = g.o_groups, ol = g.o_lora;
    Mat vha;
    if (!get_mat(path, p, pre + "attn_q_a.weight", w.q_a, err) ||
        !get_mat(path, p, pre + "attn_q_b.weight", w.q_b, err) ||
        !get_mat(path, p, pre + "attn_kv.weight", w.kv, err) ||
        !get_mat(path, p, pre + "attn_output_a.weight", w.o_a, err) ||
        !get_mat(path, p, pre + "attn_output_b.weight", w.o_b, err) ||
        !get_mat(path, p, pre + "attn_gate.weight", w.gate, err) ||
        !get_mat(path, p, pre + "attn_compressor_kv.weight", w.comp_kv, err) ||
        !get_mat(path, p, pre + "attn_compressor_gate.weight", w.comp_gate, err) ||
        !get_mat(path, p, pre + "attn_compressor_ape.weight", w.ape, err) ||
        !get_vec(path, p, pre + "attn_q_a_norm.weight", w.q_a_norm, err) ||
        !get_vec(path, p, pre + "attn_kv_a_norm.weight", w.kv_norm, err) ||
        !get_vec(path, p, pre + "attn_sinks.weight", w.sinks, err) ||
        !get_mat(path, p, pre + "attn_vha.weight", vha, err) ||
        !get_vec(path, p, pre + "attn_compressor_norm.weight", w.comp_norm, err))
        return false;
    w.vha = vha.w;
    return shape_ok(w.q_a, g.q_lora, g.n_embd, pre + "attn_q_a.weight", err) &&
           shape_ok(w.q_b, nh * hd, g.q_lora, pre + "attn_q_b.weight", err) &&
           shape_ok(w.kv, hd, g.n_embd, pre + "attn_kv.weight", err) &&
           shape_ok(w.o_a, og * ol, nh * hd / og, pre + "attn_output_a.weight", err) &&
           shape_ok(w.o_b, g.n_embd, og * ol, pre + "attn_output_b.weight", err) &&
           shape_ok(w.gate, og * ol, g.q_lora, pre + "attn_gate.weight", err) &&
           shape_ok(w.comp_kv, hd, g.n_embd, pre + "attn_compressor_kv.weight", err) &&
           shape_ok(w.comp_gate, hd, g.n_embd, pre + "attn_compressor_gate.weight", err) &&
           shape_ok(w.ape, ratio, hd, pre + "attn_compressor_ape.weight", err) &&
           shape_ok(w.q_a_norm, g.q_lora, pre + "attn_q_a_norm.weight", err) &&
           shape_ok(w.kv_norm, hd, pre + "attn_kv_a_norm.weight", err) &&
           shape_ok(w.sinks, nh, pre + "attn_sinks.weight", err) &&
           shape_ok(vha, nh, nh, pre + "attn_vha.weight", err) &&
           shape_ok(w.comp_norm, hd, pre + "attn_compressor_norm.weight", err);
}

bool load_mla(const std::string& path, const Pack& p, int layer, MlaWeights& w, std::string& err) {
    const Geometry& g = p.geo;
    if (is_hca(g, layer)) {
        err = "layer " + std::to_string(layer) + " is not MLA";
        return false;
    }
    const std::string pre = "blk." + std::to_string(layer) + ".";
    const int nh = g.n_head, nope = g.mla_qk - g.rope_dim, rot = g.rope_dim;
    Mat vha;
    if (!get_mat(path, p, pre + "attn_q_a.weight", w.q_a, err) ||
        !get_mat(path, p, pre + "attn_q_b.weight", w.q_b, err) ||
        !get_mat(path, p, pre + "attn_kv_a_mqa.weight", w.kv_a, err) ||
        !get_mat(path, p, pre + "attn_kv_b.weight", w.kv_b, err) ||
        !get_mat(path, p, pre + "attn_output.weight", w.o, err) ||
        !get_mat(path, p, pre + "attn_gate.weight", w.gate, err) ||
        !get_mat(path, p, pre + "indexer.attn_q_b.weight", w.idx_q_b, err) ||
        !get_mat(path, p, pre + "indexer.attn_k.weight", w.idx_k, err) ||
        !get_mat(path, p, pre + "indexer.proj.weight", w.idx_proj, err) ||
        !get_vec(path, p, pre + "attn_q_a_norm.weight", w.q_a_norm, err) ||
        !get_vec(path, p, pre + "attn_kv_a_norm.weight", w.kv_a_norm, err) ||
        !get_vec(path, p, pre + "attn_sinks.weight", w.sinks, err) ||
        !get_mat(path, p, pre + "attn_vha.weight", vha, err) ||
        !get_vec(path, p, pre + "indexer.k_norm.weight", w.idx_k_norm, err) ||
        !get_vec(path, p, pre + "indexer.k_norm.bias", w.idx_k_norm_b, err))
        return false;
    w.vha = vha.w;
    return shape_ok(w.q_a, g.q_lora, g.n_embd, pre + "attn_q_a.weight", err) &&
           shape_ok(w.q_b, nh * g.mla_qk, g.q_lora, pre + "attn_q_b.weight", err) &&
           shape_ok(w.kv_a, g.kv_lora + rot, g.n_embd, pre + "attn_kv_a_mqa.weight", err) &&
           shape_ok(w.kv_b, nh * (nope + g.mla_v), g.kv_lora, pre + "attn_kv_b.weight", err) &&
           shape_ok(w.o, g.n_embd, nh * g.mla_v, pre + "attn_output.weight", err) &&
           shape_ok(w.gate, nh * g.mla_v, g.q_lora, pre + "attn_gate.weight", err) &&
           shape_ok(w.idx_q_b, g.idx_heads * g.idx_dim, g.q_lora, pre + "indexer.attn_q_b.weight", err) &&
           shape_ok(w.idx_k, g.idx_dim, g.n_embd, pre + "indexer.attn_k.weight", err) &&
           shape_ok(w.idx_proj, g.idx_heads, g.n_embd, pre + "indexer.proj.weight", err) &&
           shape_ok(w.q_a_norm, g.q_lora, pre + "attn_q_a_norm.weight", err) &&
           shape_ok(w.kv_a_norm, g.kv_lora, pre + "attn_kv_a_norm.weight", err) &&
           shape_ok(w.sinks, nh, pre + "attn_sinks.weight", err) &&
           shape_ok(vha, nh, nh, pre + "attn_vha.weight", err) &&
           shape_ok(w.idx_k_norm, g.idx_dim, pre + "indexer.k_norm.weight", err) &&
           shape_ok(w.idx_k_norm_b, g.idx_dim, pre + "indexer.k_norm.bias", err);
}

// ------------------------------------------------------------ HCA

HcaPrepared hca_prepare(const Geometry& g, const HcaWeights& w, const std::vector<Vec>& x) {
    const int T = (int) x.size();
    const int nh = g.n_head, hd = g.head_dim, ratio = g.compress_ratio[0] ? g.compress_ratio[0] : 128;
    const float eps = g.rms_eps;
    const RopeParams rope = hca_rope(g);
    const int off = hd - g.rope_dim;

    HcaPrepared p;
    p.T = T;
    p.qr.resize(T);
    p.q.resize((size_t) T * nh * hd);
    p.kv.resize((size_t) T * hd);
    std::vector<Vec> skv(T), ssc(T);
    for (int t = 0; t < T; ++t) {
        p.qr[t] = matvec(w.q_a, x[t].data());
        rmsnorm_inplace(p.qr[t], &w.q_a_norm, eps);
        Vec qf = matvec(w.q_b, p.qr[t].data());
        for (int h = 0; h < nh; ++h) {
            float* qh = p.q.data() + ((size_t) t * nh + h) * hd;
            std::copy(qf.begin() + h * hd, qf.begin() + (h + 1) * hd, qh);
            Vec qhv(qh, qh + hd);
            rmsnorm_inplace(qhv, nullptr, eps);
            std::copy(qhv.begin(), qhv.end(), qh);
            rope_inplace(qh, off, t, rope);
        }
        float* kvt = p.kv.data() + (size_t) t * hd;
        Vec kvv = matvec(w.kv, x[t].data());
        rmsnorm_inplace(kvv, &w.kv_norm, eps);
        std::copy(kvv.begin(), kvv.end(), kvt);
        rope_inplace(kvt, off, t, rope);
        skv[t] = matvec(w.comp_kv, x[t].data());
        ssc[t] = matvec(w.comp_gate, x[t].data());
        for (int d = 0; d < hd; ++d) ssc[t][d] += w.ape.row(t % ratio)[d];
    }

    // the compressor: one entry per completed block, a per-dim softmax over the block's positions
    const int nb = T / ratio;
    p.nb = nb;
    p.comp.resize((size_t) nb * hd, 0.f);
    for (int b = 0; b < nb; ++b) {
        Vec compb(hd, 0.f);
        for (int d = 0; d < hd; ++d) {
            float mx = -kInf;
            for (int i = 0; i < ratio; ++i) mx = std::max(mx, ssc[b * ratio + i][d]);
            double den = 0.0;
            for (int i = 0; i < ratio; ++i) den += std::exp((double) ssc[b * ratio + i][d] - mx);
            for (int i = 0; i < ratio; ++i)
                compb[d] += (float) (std::exp((double) ssc[b * ratio + i][d] - mx) / den) *
                            skv[b * ratio + i][d];
        }
        rmsnorm_inplace(compb, &w.comp_norm, eps);
        std::copy(compb.begin(), compb.end(), p.comp.data() + (size_t) b * hd);
        rope_inplace(p.comp.data() + (size_t) b * hd, off, (int64_t) (b + 1) * ratio - 1, rope);
    }
    return p;
}

void hca_attention_ref(const Geometry& g, const HcaWeights& w, const HcaPrepared& p, int t, int h,
                       float* out) {
    const int nh = g.n_head, hd = g.head_dim, ratio = g.compress_ratio[0] ? g.compress_ratio[0] : 128;
    const float scale = 1.f / std::sqrt((float) hd);
    const int j0 = std::max(0, t - g.window + 1);
    const int nraw = t - j0 + 1;
    const int ncomp = t / ratio;   // completed blocks strictly before this token's block
    const float* qh = p.q.data() + ((size_t) t * nh + h) * hd;
    Vec scores(nraw + ncomp);
    for (int j = j0; j <= t; ++j)
        scores[j - j0] = scale * dot(qh, p.kv.data() + (size_t) j * hd, hd);
    for (int b = 0; b < ncomp; ++b)
        scores[nraw + b] = scale * dot(qh, p.comp.data() + (size_t) b * hd, hd);
    const Vec pr = softmax_with_sink(scores, w.sinks[h]);
    std::fill(out, out + hd, 0.f);
    for (int j = j0; j <= t; ++j)
        for (int d = 0; d < hd; ++d) out[d] += pr[j - j0] * p.kv[(size_t) j * hd + d];
    for (int b = 0; b < ncomp; ++b)
        for (int d = 0; d < hd; ++d) out[d] += pr[nraw + b] * p.comp[(size_t) b * hd + d];
}

std::vector<Vec> hca_forward(const Geometry& g, const HcaWeights& w, const std::vector<Vec>& x) {
    const HcaPrepared p = hca_prepare(g, w, x);
    const int T = p.T;
    const int nh = g.n_head, hd = g.head_dim;
    const int og = g.o_groups, ol = g.o_lora, hpg = nh / og;
    const RopeParams rope = hca_rope(g);
    const int off = hd - g.rope_dim;

    std::vector<Vec> out(T, Vec(g.n_embd, 0.f));
    for (int t = 0; t < T; ++t) {
        std::vector<Vec> heads(nh, Vec(hd, 0.f));
        for (int h = 0; h < nh; ++h) {
            hca_attention_ref(g, w, p, t, h, heads[h].data());
            rope_back_inplace(heads[h].data(), off, t, rope);
        }
        head_mix(heads, w.vha);
        const Vec gatev = matvec(w.gate, p.qr[t].data());
        Vec oa(og * ol);
        for (int gg = 0; gg < og; ++gg) {
            Vec slice(hpg * hd);
            for (int hh = 0; hh < hpg; ++hh)
                std::copy(heads[gg * hpg + hh].begin(), heads[gg * hpg + hh].end(),
                          slice.begin() + hh * hd);
            for (int r = 0; r < ol; ++r) {
                const float acc = dot(w.o_a.row(gg * ol + r), slice.data(), hpg * hd);
                oa[gg * ol + r] = acc * sigmoid(gatev[gg * ol + r]);
            }
        }
        out[t] = matvec(w.o_b, oa.data());
    }
    return out;
}

// ------------------------------------------------------------ MLA

MlaPrepared mla_prepare(const Geometry& g, const MlaWeights& w, const std::vector<Vec>& x) {
    const int T = (int) x.size();
    const int nh = g.n_head, nope = g.mla_qk - g.rope_dim, rot = g.rope_dim, v = g.mla_v;
    const float eps = g.rms_eps;
    const RopeParams rope = plain_rope(g);

    MlaPrepared p;
    p.T = T;
    p.q_c.resize((size_t) T * g.q_lora);
    p.gate.resize((size_t) T * nh * v);
    p.q_abs.resize((size_t) T * nh * g.kv_lora);
    p.q_pe.resize((size_t) T * nh * rot);
    p.kv_c.resize((size_t) T * g.kv_lora);
    p.k_pe.resize((size_t) T * rot);
    p.ik.resize((size_t) T * g.idx_dim);
    p.iq.resize((size_t) T * g.idx_heads * g.idx_dim);
    p.iw.resize((size_t) T * g.idx_heads);
    for (int t = 0; t < T; ++t) {
        Vec q_c = matvec(w.q_a, x[t].data());
        rmsnorm_inplace(q_c, &w.q_a_norm, eps);
        std::copy(q_c.begin(), q_c.end(), p.q_c.data() + (size_t) t * g.q_lora);
        const Vec gv = matvec(w.gate, q_c.data());
        for (int i = 0; i < nh * v; ++i) p.gate[(size_t) t * nh * v + i] = sigmoid(gv[i]);
        const Vec qf = matvec(w.q_b, q_c.data());
        const Vec kvf = matvec(w.kv_a, x[t].data());
        Vec kv_c(kvf.begin(), kvf.begin() + g.kv_lora);
        rmsnorm_inplace(kv_c, &w.kv_a_norm, eps);
        std::copy(kv_c.begin(), kv_c.end(), p.kv_c.data() + (size_t) t * g.kv_lora);
        std::copy(kvf.begin() + g.kv_lora, kvf.end(), p.k_pe.data() + (size_t) t * rot);
        rope_inplace(p.k_pe.data() + (size_t) t * rot, 0, t, rope);
        for (int h = 0; h < nh; ++h) {
            const float* qh = qf.data() + h * g.mla_qk;
            // absorb k_b into the query: rows [h*(nope+v), h*(nope+v)+nope) of kv_b
            float* qa = p.q_abs.data() + ((size_t) t * nh + h) * g.kv_lora;
            for (int c = 0; c < g.kv_lora; ++c) {
                double acc = 0.0;
                for (int n = 0; n < nope; ++n) acc += (double) qh[n] * w.kv_b.row(h * (nope + v) + n)[c];
                qa[c] = (float) acc;
            }
            float* qp = p.q_pe.data() + ((size_t) t * nh + h) * rot;
            std::copy(qh + nope, qh + nope + rot, qp);
            rope_inplace(qp, 0, t, rope);
        }
    }

    // the indexer inputs: LayerNorm + NEOX rope keys, roped queries, scaled head weights
    const float is = 1.f / std::sqrt((float) (g.idx_dim * g.idx_heads));
    for (int t = 0; t < T; ++t) {
        Vec ik = matvec(w.idx_k, x[t].data());
        layernorm_inplace(ik, w.idx_k_norm, w.idx_k_norm_b, 1e-6f);
        std::copy(ik.begin(), ik.end(), p.ik.data() + (size_t) t * g.idx_dim);
        rope_neox_inplace(p.ik.data() + (size_t) t * g.idx_dim, t, rope);
        const Vec iqf = matvec(w.idx_q_b, p.q_c.data() + (size_t) t * g.q_lora);
        for (int h = 0; h < g.idx_heads; ++h) {
            float* qh = p.iq.data() + ((size_t) t * g.idx_heads + h) * g.idx_dim;
            std::copy(iqf.begin() + h * g.idx_dim, iqf.begin() + (h + 1) * g.idx_dim, qh);
            rope_neox_inplace(qh, t, rope);
        }
        Vec iw = matvec(w.idx_proj, x[t].data());
        for (int h = 0; h < g.idx_heads; ++h) p.iw[(size_t) t * g.idx_heads + h] = iw[h] * is;
    }
    return p;
}

void mla_attention_ref(const Geometry& g, const MlaWeights& w, const MlaPrepared& p, int t, int h,
                       float* out) {
    const int nh = g.n_head, nope = g.mla_qk - g.rope_dim, rot = g.rope_dim, v = g.mla_v;
    const float scale = 1.f / std::sqrt((float) g.mla_qk);
    const float* qa = p.q_abs.data() + ((size_t) t * nh + h) * g.kv_lora;
    const float* qp = p.q_pe.data() + ((size_t) t * nh + h) * rot;
    Vec scores(t + 1);
    for (int j = 0; j <= t; ++j) {
        const float s1 = dot(qa, p.kv_c.data() + (size_t) j * g.kv_lora, g.kv_lora);
        const float s2 = dot(qp, p.k_pe.data() + (size_t) j * rot, rot);
        scores[j] = scale * (s1 + s2);
    }
    const Vec pr = softmax_with_sink(scores, w.sinks[h]);
    Vec a(g.kv_lora, 0.f);
    for (int j = 0; j <= t; ++j)
        for (int c = 0; c < g.kv_lora; ++c) a[c] += pr[j] * p.kv_c[(size_t) j * g.kv_lora + c];
    for (int r = 0; r < v; ++r)   // v_b: rows [h*(nope+v)+nope, (h+1)*(nope+v))
        out[r] = dot(w.kv_b.row(h * (nope + v) + nope + r), a.data(), g.kv_lora);
}

float mla_indexer_ref(const Geometry& g, const MlaPrepared& p, int t, int j) {
    float s = 0.f;
    for (int h = 0; h < g.idx_heads; ++h)
        s += std::max(0.f, dot(p.iq.data() + ((size_t) t * g.idx_heads + h) * g.idx_dim,
                               p.ik.data() + (size_t) j * g.idx_dim, g.idx_dim)) *
             p.iw[(size_t) t * g.idx_heads + h];
    return s;
}

MlaResult mla_forward(const Geometry& g, const MlaWeights& w, const std::vector<Vec>& x) {
    const MlaPrepared p = mla_prepare(g, w, x);
    const int T = p.T;
    const int nh = g.n_head, v = g.mla_v;

    MlaResult res;
    res.out.assign(T, Vec(g.n_embd, 0.f));
    for (int t = 0; t < T; ++t) {
        std::vector<Vec> heads(nh, Vec(v, 0.f));
        for (int h = 0; h < nh; ++h) mla_attention_ref(g, w, p, t, h, heads[h].data());
        head_mix(heads, w.vha);
        Vec mix(nh * v);
        for (int h = 0; h < nh; ++h)
            for (int r = 0; r < v; ++r) mix[h * v + r] = heads[h][r] * p.gate[(size_t) t * nh * v + h * v + r];
        res.out[t] = matvec(w.o, mix.data());
    }

    // the lightning indexer scores, -inf above the diagonal
    res.idx_scores.assign(T, Vec(T, -kInf));
    for (int t = 0; t < T; ++t)
        for (int j = 0; j <= t; ++j) res.idx_scores[t][j] = mla_indexer_ref(g, p, t, j);
    return res;
}

// ------------------------------------------------------------ mHC-4 hyper-connections

bool load_hc(const std::string& path, const Pack& p, int layer, bool attn, HcWeights& w, std::string& err) {
    const std::string pre = "blk." + std::to_string(layer) + ".hc_" + (attn ? "attn" : "ffn") + "_";
    if (!get_mat(path, p, pre + "fn.weight", w.fn, err)) return false;
    if (!get_vec(path, p, pre + "scale.weight", w.scale, err)) return false;
    if (!get_vec(path, p, pre + "base.weight", w.base, err)) return false;
    const int mixes = (2 + p.geo.hc_mult) * p.geo.hc_mult;
    return shape_ok(w.fn, mixes, p.geo.hc_mult * p.geo.n_embd, pre + "fn.weight", err) &&
           shape_ok(w.scale, 3, pre + "scale.weight", err) && shape_ok(w.base, mixes, pre + "base.weight", err);
}

bool load_hc_head(const std::string& path, const Pack& p, HcWeights& w, std::string& err) {
    if (!get_mat(path, p, "output_hc_fn.weight", w.fn, err)) return false;
    if (!get_vec(path, p, "output_hc_scale.weight", w.scale, err)) return false;
    if (!get_vec(path, p, "output_hc_base.weight", w.base, err)) return false;
    return shape_ok(w.fn, p.geo.hc_mult, p.geo.hc_mult * p.geo.n_embd, "output_hc_fn.weight", err) &&
           shape_ok(w.scale, 1, "output_hc_scale.weight", err) &&
           shape_ok(w.base, p.geo.hc_mult, "output_hc_base.weight", err);
}

void sinkhorn(Vec& m, int iters, float eps) {
    const int hc = 4;
    auto norm_cols = [&]() {  // over src per dst
        for (int dst = 0; dst < hc; ++dst) {
            double s = eps;
            for (int src = 0; src < hc; ++src) s += m[src * hc + dst];
            for (int src = 0; src < hc; ++src) m[src * hc + dst] = (float) (m[src * hc + dst] / s);
        }
    };
    auto norm_rows = [&]() {  // over dst per src
        for (int src = 0; src < hc; ++src) {
            double s = eps;
            for (int dst = 0; dst < hc; ++dst) s += m[src * hc + dst];
            for (int dst = 0; dst < hc; ++dst) m[src * hc + dst] = (float) (m[src * hc + dst] / s);
        }
    };
    norm_cols();
    for (int i = 1; i < iters; ++i) {
        norm_rows();
        norm_cols();
    }
}

HcMixes hc_mixes(const Geometry& g, const HcWeights& w, const std::vector<Vec>& streams) {
    const int hc = (int) streams.size();
    const int H = (int) streams[0].size();
    Vec flat;
    flat.reserve((size_t) hc * H);
    for (const Vec& s : streams) flat.insert(flat.end(), s.begin(), s.end());
    double ss = 0.0;
    for (float v : flat) ss += (double) v * v;
    const float rms = (float) std::sqrt(ss / flat.size()) + g.rms_eps;
    Vec mixes = matvec(w.fn, flat.data());
    for (float& v : mixes) v /= rms;
    HcMixes m;
    m.pre.resize(hc);
    m.post.resize(hc);
    m.comb.resize(hc * hc);
    for (int s = 0; s < hc; ++s) {
        m.pre[s] = sigmoid(mixes[s] * w.scale[0] + w.base[s]) + g.hc_eps;
        m.post[s] = 2.f * sigmoid(mixes[hc + s] * w.scale[1] + w.base[hc + s]);
    }
    for (int i = 0; i < hc * hc; ++i) m.comb[i] = mixes[2 * hc + i] * w.scale[2] + w.base[2 * hc + i];
    // softmax over dst per src, then +eps, then Sinkhorn
    for (int src = 0; src < hc; ++src) {
        float mx = m.comb[src * hc];
        for (int dst = 1; dst < hc; ++dst) mx = std::max(mx, m.comb[src * hc + dst]);
        double den = 0.0;
        for (int dst = 0; dst < hc; ++dst) {
            m.comb[src * hc + dst] = (float) std::exp((double) m.comb[src * hc + dst] - mx);
            den += m.comb[src * hc + dst];
        }
        for (int dst = 0; dst < hc; ++dst) m.comb[src * hc + dst] = (float) (m.comb[src * hc + dst] / den);
    }
    for (float& v : m.comb) v += g.hc_eps;
    sinkhorn(m.comb, g.hc_sinkhorn, g.hc_eps);
    return m;
}

Vec hc_combine_pre(const std::vector<Vec>& streams, const Vec& pre) {
    Vec out(streams[0].size(), 0.f);
    for (size_t s = 0; s < streams.size(); ++s)
        for (size_t d = 0; d < out.size(); ++d) out[d] += pre[s] * streams[s][d];
    return out;
}

std::vector<Vec> hc_post_combine(const Vec& x, const std::vector<Vec>& residual, const Vec& post,
                                 const Vec& comb) {
    const int hc = (int) residual.size();
    std::vector<Vec> out(hc, Vec(x.size(), 0.f));
    for (int dst = 0; dst < hc; ++dst) {
        for (size_t d = 0; d < x.size(); ++d) out[dst][d] = x[d] * post[dst];
        for (int src = 0; src < hc; ++src) {
            const float c = comb[src * hc + dst];
            for (size_t d = 0; d < x.size(); ++d) out[dst][d] += residual[src][d] * c;
        }
    }
    return out;
}

Vec hc_head(const Geometry& g, const HcWeights& w, const std::vector<Vec>& streams) {
    const int hc = (int) streams.size();
    Vec flat;
    for (const Vec& s : streams) flat.insert(flat.end(), s.begin(), s.end());
    double ss = 0.0;
    for (float v : flat) ss += (double) v * v;
    const float inv = 1.f / (float) std::sqrt(ss / flat.size() + g.rms_eps);
    for (float& v : flat) v *= inv;
    const Vec mixes = matvec(w.fn, flat.data());
    Vec out(streams[0].size(), 0.f);
    for (int s = 0; s < hc; ++s) {
        const float p = sigmoid(mixes[s] * w.scale[0] + w.base[s]) + g.hc_eps;
        for (size_t d = 0; d < out.size(); ++d) out[d] += p * streams[s][d];
    }
    return out;
}

Vec hc_mean(const std::vector<Vec>& streams) {
    Vec out(streams[0].size(), 0.f);
    for (const Vec& s : streams)
        for (size_t d = 0; d < out.size(); ++d) out[d] += s[d];
    for (float& v : out) v /= (float) streams.size();
    return out;
}

// ------------------------------------------------------------ latent MoE + SiTU

float situ_gate(float v, float beta) { return beta * std::tanh(v / beta) * sigmoid(v); }
float situ_up(float v, float lb) { return lb > 0.f ? lb * std::tanh(v / lb) : v; }

bool load_moe(const std::string& path, const Pack& p, int layer, MoeWeights& w, std::string& err) {
    const Geometry& g = p.geo;
    const std::string pre = "blk." + std::to_string(layer) + ".";
    if (!get_mat(path, p, pre + "ffn_gate_inp.weight", w.gate_inp, err)) return false;
    if (!get_vec(path, p, pre + "exp_probs_b.bias", w.probs_b, err)) return false;
    if (!get_vec(path, p, pre + "exp_scale.weight", w.exp_scale, err)) return false;
    if (!get_mat(path, p, pre + "ffn_latent_down.weight", w.latent_down, err)) return false;
    if (!get_vec(path, p, pre + "ffn_latent_norm.weight", w.latent_norm, err)) return false;
    if (!get_mat(path, p, pre + "ffn_latent_up.weight", w.latent_up, err)) return false;
    if (!get_mat(path, p, pre + "ffn_gate_shexp.weight", w.sh_gate, err)) return false;
    if (!get_mat(path, p, pre + "ffn_up_shexp.weight", w.sh_up, err)) return false;
    if (!get_mat(path, p, pre + "ffn_down_shexp.weight", w.sh_down, err)) return false;
    return shape_ok(w.gate_inp, 2 * g.n_expert, g.n_embd, pre + "ffn_gate_inp.weight", err) &&
           shape_ok(w.probs_b, g.n_expert, pre + "exp_probs_b.bias", err) &&
           shape_ok(w.exp_scale, g.n_expert, pre + "exp_scale.weight", err) &&
           shape_ok(w.latent_down, g.latent, g.n_embd, pre + "ffn_latent_down.weight", err) &&
           shape_ok(w.latent_norm, g.latent, pre + "ffn_latent_norm.weight", err) &&
           shape_ok(w.latent_up, g.n_embd, g.latent, pre + "ffn_latent_up.weight", err) &&
           shape_ok(w.sh_gate, g.n_ff_exp, g.n_embd, pre + "ffn_gate_shexp.weight", err) &&
           shape_ok(w.sh_up, g.n_ff_exp, g.n_embd, pre + "ffn_up_shexp.weight", err) &&
           shape_ok(w.sh_down, g.n_embd, g.n_ff_exp, pre + "ffn_down_shexp.weight", err);
}

bool read_expert(const std::string& path, const Pack& p, int moe_index, int e, int role, Mat& out,
                 std::string& err) {
    const Geometry& g = p.geo;
    if (moe_index < 0 || moe_index >= (int) p.experts.size()) {
        err = "no experts row " + std::to_string(moe_index);
        return false;
    }
    if (e < 0 || e >= g.n_expert || role < 0 || role > 2) {
        err = "expert/role out of range";
        return false;
    }
    const ExpertRow& row = p.experts[moe_index];
    const uint64_t rb_lat = mxfp4_row_bytes(g.latent), rb_ff = mxfp4_row_bytes(g.n_ff_exp);
    // blob = gate (FF rows of LAT) | up (FF rows of LAT) | down (LAT rows of FF) | 16-byte tail
    const int rows = role == 2 ? g.latent : g.n_ff_exp;
    const int cols = role == 2 ? g.n_ff_exp : g.latent;
    const uint64_t rb = role == 2 ? rb_ff : rb_lat;
    const uint64_t base = p.experts_range.offset + row.offset + (uint64_t) e * row.blob_bytes +
                          (role == 0 ? 0 : role == 1 ? (uint64_t) g.n_ff_exp * rb_lat
                                                     : 2 * (uint64_t) g.n_ff_exp * rb_lat);
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    f.seekg((std::streamoff) base);
    std::vector<uint8_t> buf((size_t) rb * rows);
    f.read((char*) buf.data(), (std::streamsize) buf.size());
    if (!f) {
        err = "short read on experts blob";
        return false;
    }
    out.rows = rows;
    out.cols = cols;
    out.w.resize((size_t) rows * cols);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < cols / 32; ++b)
            dequantize_mxfp4(buf.data() + (size_t) r * rb + b * 17, out.w.data() + (size_t) r * cols + b * 32);
    return true;
}

Vec moe_forward(const Geometry& g, const std::string& path, const Pack& p, int moe_index,
                const MoeWeights& w, const Vec& x, std::string& err) {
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
        if (!read_expert(path, p, moe_index, e, 0, w1, err) || !read_expert(path, p, moe_index, e, 1, w3, err) ||
            !read_expert(path, p, moe_index, e, 2, w2, err))
            return {};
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

// ------------------------------------------------------------ MultiMax

Vec multimax(const Geometry& g, const Vec& logits) {
    const float* r = g.multimax.data();
    const float* t = g.multimax.data() + 4;
    Vec out(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        const float l = logits[i];
        out[i] = l + t[0] * std::max(r[0] - l, 0.f) + t[1] * std::max(l - r[1], 0.f) +
                 t[2] * std::max(r[2] - l, 0.f) * std::max(r[2] - l, 0.f) +
                 t[3] * std::max(l - r[3], 0.f) * std::max(l - r[3], 0.f);
    }
    return out;
}

}  // namespace basalt::models::ernie55::ref
