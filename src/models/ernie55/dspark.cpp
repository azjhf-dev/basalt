// src/models/ernie55/dspark.cpp - see dspark.hpp.
#include "models/ernie55/dspark.hpp"

#include <cstring>

namespace basalt::models::ernie55 {

namespace {

// The exact non-expert tensor set of one stage, with the dtype the real checkpoint carries for it. FP8
// linears (E4M3) each need an F32 scale grid: the sibling ".weight_scale_inv", or "_scale_inv" for
// linear_o_group_proj (the checkpoint's own inconsistent suffix, kept).
struct StageEntry {
    const char* suffix;
    const char* dtype;
};
constexpr StageEntry kStageEntries[] = {
    {"input_layernorm.weight", "BF16"},
    {"post_attention_layernorm.weight", "BF16"},
    {"self_attn.gate_proj.weight", "F8_E4M3"},
    {"self_attn.linear_q_down_proj.weight", "F8_E4M3"},
    {"self_attn.linear_q_up_proj.weight", "F8_E4M3"},
    {"self_attn.linear_kv_proj.weight", "F8_E4M3"},
    {"self_attn.linear_o_group_proj", "F8_E4M3"},
    {"self_attn.o_proj.weight", "F8_E4M3"},
    {"self_attn.q_layernorm.weight", "BF16"},
    {"self_attn.kv_layernorm.weight", "BF16"},
    {"self_attn.core_attention.attn_sink", "F32"},
    {"self_attn.vha_postmix_U", "BF16"},
    {"self_attn.vha_postmix_V", "BF16"},
    {"self_attention_hyper_connection.mapping_proj.weight", "F32"},
    {"self_attention_hyper_connection.bias", "F32"},
    {"self_attention_hyper_connection.alpha_pre", "F32"},
    {"self_attention_hyper_connection.alpha_post", "F32"},
    {"self_attention_hyper_connection.alpha_res", "F32"},
    {"mlp_hyper_connection.mapping_proj.weight", "F32"},
    {"mlp_hyper_connection.bias", "F32"},
    {"mlp_hyper_connection.alpha_pre", "F32"},
    {"mlp_hyper_connection.alpha_post", "F32"},
    {"mlp_hyper_connection.alpha_res", "F32"},
    {"block_sparse_moe.gate.weight", "BF16"},
    {"block_sparse_moe.gate.weight_1", "BF16"},
    {"block_sparse_moe.e_score_correction_bias", "F32"},
    {"block_sparse_moe.gate.routed_scaling_factor_param", "F32"},
    {"block_sparse_moe.latent_norm.weight", "BF16"},
    {"block_sparse_moe.fc1_latent_proj.weight", "F8_E4M3"},
    {"block_sparse_moe.fc2_latent_proj.weight", "F8_E4M3"},
    {"block_sparse_moe.shared_experts.w1.weight", "F8_E4M3"},
    {"block_sparse_moe.shared_experts.w3.weight", "F8_E4M3"},
    {"block_sparse_moe.shared_experts.w2.weight", "F8_E4M3"},
};

bool shape_is(const DsparkTensor& t, const std::vector<int64_t>& want) {
    return t.shape == want;
}

std::string shape_str(const DsparkTensor& t) {
    std::string s = "[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(t.shape[i]);
    }
    return s + "]";
}

uint64_t ceil128(uint64_t n) { return (n + 127) / 128; }

// The FP8 scale grid sibling of `base`: tries the checkpoint's two suffixes.
const DsparkTensor* scale_of(const DsparkStage& st, const std::string& base) {
    if (const DsparkTensor* t = st.find(base + ".weight_scale_inv")) return t;
    return st.find(base + "_scale_inv");
}

bool check_scale(const DsparkStage& st, const std::pair<const std::string, DsparkTensor>& kv,
                 int64_t rows, int64_t cols,
                 std::string& err) {
    const DsparkTensor* s = scale_of(st, kv.first);
    if (!s) {
        err = kv.second.name + " has no scale grid";
        return false;
    }
    if (s->dtype != "F32" || !shape_is(*s, {(int64_t) ceil128(rows), (int64_t) ceil128(cols)})) {
        err = s->name + " must be F32 [" + std::to_string(ceil128(rows)) + ", " +
              std::to_string(ceil128(cols)) + "], is " + s->dtype + " " + shape_str(*s);
        return false;
    }
    return true;
}

}  // namespace

bool resolve_dspark(const Pack& p, Dspark& out, std::string& err) {
    out = Dspark{};
    const Geometry& g = p.geo;
    const int64_t H = g.n_embd, V = g.n_vocab, R = g.dspark_markov_rank;
    const int64_t LAT = g.latent, FF = g.n_ff_exp;
    const int n_stages = (int) g.dspark_targets.size();

    // group the manifest into stages and heads
    std::map<std::string, DsparkTensor> heads;
    std::map<int, DsparkStage> stages;
    for (const auto& [name, e] : p.dspark_manifest.members) {
        DsparkTensor t;
        t.name = name;
        t.dtype = e.get("dtype")->s;
        for (const auto& d : e.get("shape")->items) t.shape.push_back(d.i64());
        t.offset = e.get("offset")->u64();
        t.bytes = e.get("bytes")->u64();
        int stage = -1;
        if (name.rfind("model.mtp.", 0) == 0) {
            const size_t dot = name.find('.', 10);
            if (dot != std::string::npos && dot > 10) {
                const std::string num = name.substr(10, dot - 10);
                if (!num.empty() && num.find_first_not_of("0123456789") == std::string::npos)
                    stage = std::stoi(num);
            }
        }
        if (stage >= 0) {
            DsparkStage& st = stages[stage];
            st.index = stage;
            st.t[name.substr(name.find('.', 10) + 1)] = t;
        } else {
            heads[name] = t;
        }
    }

    if ((int) stages.size() != n_stages) {
        err = "the drafter has " + std::to_string(stages.size()) + " stages, the pack's dspark targets name " +
              std::to_string(n_stages);
        return false;
    }

    // per stage: the exact tensor set, dtypes, geometry-derived shapes, expert table
    for (int s = 0; s < n_stages; ++s) {
        auto it = stages.find(s);
        if (it == stages.end()) {
            err = "drafter stage " + std::to_string(s) + " is missing";
            return false;
        }
        DsparkStage& st = it->second;
        for (const StageEntry& se : kStageEntries) {
            auto jt = st.t.find(se.suffix);
            if (jt == st.t.end()) {
                err = "model.mtp." + std::to_string(s) + "." + se.suffix + " is missing";
                return false;
            }
            if (jt->second.dtype != se.dtype) {
                err = jt->second.name + " must be " + se.dtype + ", is " + jt->second.dtype;
                return false;
            }
        }
        // geometry-derived shape checks
        const std::pair<const char*, std::vector<int64_t>> geo_shapes[] = {
            {"input_layernorm.weight", {H}},
            {"post_attention_layernorm.weight", {H}},
            {"block_sparse_moe.gate.weight", {g.n_expert, H}},
            {"block_sparse_moe.gate.weight_1", {g.n_expert, H}},
            {"block_sparse_moe.e_score_correction_bias", {g.n_expert}},
            {"block_sparse_moe.gate.routed_scaling_factor_param", {g.n_expert}},
            {"block_sparse_moe.latent_norm.weight", {LAT}},
            {"block_sparse_moe.fc1_latent_proj.weight", {LAT, H}},
            {"block_sparse_moe.fc2_latent_proj.weight", {H, LAT}},
            {"block_sparse_moe.shared_experts.w1.weight", {FF, H}},
            {"block_sparse_moe.shared_experts.w3.weight", {FF, H}},
            {"block_sparse_moe.shared_experts.w2.weight", {H, FF}},
            {"self_attention_hyper_connection.mapping_proj.weight", {4 * H, 24}},
            {"mlp_hyper_connection.mapping_proj.weight", {4 * H, 24}},
            {"self_attention_hyper_connection.bias", {24}},
            {"mlp_hyper_connection.bias", {24}},
        };
        for (const auto& [suffix, want] : geo_shapes) {
            const DsparkTensor& t = st.t.at(suffix);
            if (!shape_is(t, want)) {
                err = t.name + " must be " + shape_str(DsparkTensor{"", "", want, 0, 0}) + ", is " +
                      shape_str(t);
                return false;
            }
        }
        // FP8 scale grids of the geometry-checked linears
        for (const auto& kv : st.t) {
            const DsparkTensor& t = kv.second;
            if (t.dtype != "F8_E4M3" || t.shape.size() != 2) continue;
            if (!check_scale(st, kv, t.shape[0], t.shape[1], err)) return false;
        }
        // experts: n_expert of w1/w3 [ff, lat] and w2 [lat, ff] MXFP4 (I8 pairs + E8M0 scales)
        for (int e2 = 0; e2 < g.n_expert; ++e2) {
            for (const char* w : {"w1", "w3", "w2"}) {
                const int64_t rows = w[1] == '2' ? LAT : FF;
                const int64_t cols = w[1] == '2' ? FF : LAT;
                const std::string base =
                    "block_sparse_moe.experts." + std::to_string(e2) + "." + w + ".weight";
                auto jt = st.t.find(base);
                if (jt == st.t.end()) {
                    err = "model.mtp." + std::to_string(s) + "." + base + " is missing";
                    return false;
                }
                if (jt->second.dtype != "I8" || !shape_is(jt->second, {rows, cols / 2})) {
                    err = jt->second.name + " must be I8 [" + std::to_string(rows) + ", " +
                          std::to_string(cols / 2) + "], is " + jt->second.dtype + " " +
                          shape_str(jt->second);
                    return false;
                }
                auto ks = st.t.find(base + "_scale_inv");
                if (ks == st.t.end() || ks->second.dtype != "F8_E8M0" ||
                    !shape_is(ks->second, {rows, cols / 32})) {
                    err = "model.mtp." + std::to_string(s) + "." + base + "_scale_inv must be F8_E8M0 [" +
                          std::to_string(rows) + ", " + std::to_string(cols / 32) + "]";
                    return false;
                }
            }
        }
        st.experts = g.n_expert;
        // nothing else may hang off a stage
        for (const auto& kv : st.t) {
            const std::string& suf = kv.first;
            bool known = suf.rfind("block_sparse_moe.experts.", 0) == 0;
            for (const StageEntry& se : kStageEntries) known = known || suf == se.suffix;
            for (const char* tail : {"_scale_inv", ".weight_scale_inv"})
                if (suf.size() > strlen(tail) && suf.compare(suf.size() - strlen(tail), strlen(tail), tail) == 0)
                    known = true;
            if (!known) {
                err = "model.mtp." + std::to_string(s) + "." + suf + " is not part of the drafter contract";
                return false;
            }
        }
    }

    // stages 1..2 mirror stage 0's attention shapes (the geometry does not pin the MTP attention dims)
    for (const auto& kv : stages.at(0).t) {
        for (int s = 1; s < n_stages; ++s) {
            const DsparkTensor& other = stages.at(s).t.at(kv.first);
            if (other.shape != kv.second.shape) {
                err = other.name + " " + shape_str(other) + " != stage 0's " + shape_str(kv.second);
                return false;
            }
        }
    }

    // the shared heads
    const auto head = [&](const char* name, const char* dtype, std::vector<int64_t> want,
                          DsparkTensor& slot) {
        auto jt = heads.find(name);
        if (jt == heads.end()) {
            err = std::string(name) + " is missing";
            return false;
        }
        if (jt->second.dtype != dtype || !shape_is(jt->second, want)) {
            err = jt->second.name + " must be " + dtype + " " +
                  shape_str(DsparkTensor{"", "", want, 0, 0}) + ", is " + jt->second.dtype + " " +
                  shape_str(jt->second);
            return false;
        }
        slot = jt->second;
        return true;
    };
    if (!head("model.mtp.markov_head.markov_w1.weight", "BF16", {R, V}, out.heads.markov_w1)) return false;
    if (!head("model.mtp.markov_head.markov_w2.weight", "BF16", {V, R}, out.heads.markov_w2)) return false;
    if (!head("model.mtp.confidence_head.projection.weight", "BF16", {1, H + R},
              out.heads.confidence_proj))
        return false;
    if (!head("model.mtp.feature_norm.weight", "BF16", {H}, out.heads.feature_norm)) return false;
    if (!head("model.mtp.feature_projection.weight", "F8_E4M3", {H, 3 * H}, out.heads.feature_proj))
        return false;
    if (!head("model.mtp.mhc_contract.hc_head_base", "F32", {4}, out.heads.hc_base)) return false;
    if (!head("model.mtp.mhc_contract.hc_head_scale", "F32", {1}, out.heads.hc_scale)) return false;
    if (!head("model.mtp.mhc_contract.hc_head_fn", "F32", {4 * H, 4}, out.heads.hc_fn)) return false;
    if (!head("model.mtp.norm.weight", "BF16", {H}, out.heads.norm)) return false;
    const auto fps = heads.find("model.mtp.feature_projection.weight_scale_inv");
    if (fps == heads.end() || fps->second.dtype != "F32" ||
        !shape_is(fps->second, {(int64_t) ceil128(H), (int64_t) ceil128(3 * (uint64_t) H)})) {
        err = "model.mtp.feature_projection.weight_scale_inv must be F32 [" + std::to_string(ceil128(H)) +
              ", " + std::to_string(ceil128(3 * (uint64_t) H)) + "]";
        return false;
    }
    out.heads.feature_proj_scale = fps->second;
    for (const auto& kv : heads) {
        const std::string& n = kv.first;
        static const char* kHeads[] = {"model.mtp.markov_head.markov_w1.weight",
                                       "model.mtp.markov_head.markov_w2.weight",
                                       "model.mtp.confidence_head.projection.weight",
                                       "model.mtp.feature_norm.weight",
                                       "model.mtp.feature_projection.weight",
                                       "model.mtp.feature_projection.weight_scale_inv",
                                       "model.mtp.mhc_contract.hc_head_base",
                                       "model.mtp.mhc_contract.hc_head_scale",
                                       "model.mtp.mhc_contract.hc_head_fn",
                                       "model.mtp.norm.weight"};
        bool known = false;
        for (const char* h : kHeads) known = known || n == h;
        if (!known) {
            err = n + " is not part of the drafter contract";
            return false;
        }
    }

    for (auto& [i, st] : stages) out.stages.push_back(std::move(st));
    return true;
}

}  // namespace basalt::models::ernie55
