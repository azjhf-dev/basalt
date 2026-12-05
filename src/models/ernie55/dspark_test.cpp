// src/models/ernie55/dspark_test.cpp - the DSpark drafter contract: the converted tiny pack resolves end
// to end, and synthetic manifests (parsed from JSON, no file) exercise the validation's negative cases.
#include "models/ernie55/dspark.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace basalt::models::ernie55;
namespace core = basalt::core;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// The manifest the tiny checkpoint's drafter section carries (3 stages, 4 experts each, the shared
// heads), as JSON. `mutate` drops or renames one entry for the negative cases.
core::Json tiny_manifest(int H, int LAT, int FF, int NE, int VOCAB, const char* drop = nullptr,
                         const char* rename_from = nullptr, const char* rename_to = nullptr) {
    std::string j = "{";
    uint64_t off = 0;
    const auto entry = [&](const std::string& name, const char* dtype, std::vector<int64_t> shape) {
        uint64_t bytes = 1;
        int bpe = dtype == std::string("BF16") || dtype == std::string("F16") ? 2
                : dtype == std::string("F32")                                ? 4
                                                                             : 1;
        for (int64_t d : shape) bytes *= (uint64_t) d;
        bytes *= (uint64_t) bpe;
        if (j.size() > 1) j += ",";
        j += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) j += ",";
            j += std::to_string(shape[i]);
        }
        j += "],\"offset\":" + std::to_string(off) + ",\"bytes\":" + std::to_string(bytes) + "}";
        off += bytes;
    };
    const auto fp8 = [&](const std::string& base, int64_t rows, int64_t cols, bool dot_weight = true) {
        entry(base, "F8_E4M3", {rows, cols});
        const std::string sc =
            dot_weight ? base + "_scale_inv" : base.substr(0, base.size() - 7) + ".weight_scale_inv";
        entry(sc, "F32", {(rows + 127) / 128, (cols + 127) / 128});
    };
    for (int s = 0; s < 3; ++s) {
        const std::string m = "model.mtp." + std::to_string(s) + ".";
        entry(m + "input_layernorm.weight", "BF16", {H});
        entry(m + "post_attention_layernorm.weight", "BF16", {H});
        fp8(m + "self_attn.gate_proj.weight", 128, 128, false);
        fp8(m + "self_attn.linear_q_down_proj.weight", 128, H, false);
        fp8(m + "self_attn.linear_q_up_proj.weight", 256, 128, false);
        fp8(m + "self_attn.linear_kv_proj.weight", 128, H, false);
        fp8(m + "self_attn.linear_o_group_proj", 128, 128, true);
        fp8(m + "self_attn.o_proj.weight", H, 128, false);
        entry(m + "self_attn.q_layernorm.weight", "BF16", {128});
        entry(m + "self_attn.kv_layernorm.weight", "BF16", {128});
        entry(m + "self_attn.core_attention.attn_sink", "F32", {2});
        entry(m + "self_attn.vha_postmix_U", "BF16", {2, 4});
        entry(m + "self_attn.vha_postmix_V", "BF16", {2, 4});
        for (const char* kind : {"self_attention", "mlp"}) {
            const std::string hc = m + kind + "_hyper_connection.";
            entry(hc + "mapping_proj.weight", "F32", {4 * H, 24});
            entry(hc + "bias", "F32", {24});
            for (const char* a : {"alpha_pre", "alpha_post", "alpha_res"}) entry(hc + a, "F32", {1});
        }
        entry(m + "block_sparse_moe.gate.weight", "BF16", {NE, H});
        entry(m + "block_sparse_moe.gate.weight_1", "BF16", {NE, H});
        entry(m + "block_sparse_moe.e_score_correction_bias", "F32", {NE});
        entry(m + "block_sparse_moe.gate.routed_scaling_factor_param", "F32", {NE});
        entry(m + "block_sparse_moe.latent_norm.weight", "BF16", {LAT});
        fp8(m + "block_sparse_moe.fc1_latent_proj.weight", LAT, H, false);
        fp8(m + "block_sparse_moe.fc2_latent_proj.weight", H, LAT, false);
        fp8(m + "block_sparse_moe.shared_experts.w1.weight", FF, H, false);
        fp8(m + "block_sparse_moe.shared_experts.w3.weight", FF, H, false);
        fp8(m + "block_sparse_moe.shared_experts.w2.weight", H, FF, false);
        for (int e = 0; e < NE; ++e)
            for (const char* w : {"w1", "w3", "w2"}) {
                const int64_t rows = w[1] == '2' ? LAT : FF, cols = w[1] == '2' ? FF : LAT;
                entry(m + "block_sparse_moe.experts." + std::to_string(e) + "." + w + ".weight", "I8",
                      {rows, cols / 2});
                entry(m + "block_sparse_moe.experts." + std::to_string(e) + "." + w + ".weight_scale_inv",
                      "F8_E8M0", {rows, cols / 32});
            }
    }
    entry("model.mtp.markov_head.markov_w1.weight", "BF16", {256, VOCAB});
    entry("model.mtp.markov_head.markov_w2.weight", "BF16", {VOCAB, 256});
    entry("model.mtp.confidence_head.projection.weight", "BF16", {1, H + 256});
    entry("model.mtp.feature_norm.weight", "BF16", {H});
    fp8("model.mtp.feature_projection.weight", H, 3 * H, false);
    entry("model.mtp.mhc_contract.hc_head_base", "F32", {4});
    entry("model.mtp.mhc_contract.hc_head_scale", "F32", {1});
    entry("model.mtp.mhc_contract.hc_head_fn", "F32", {4 * H, 4});
    entry("model.mtp.norm.weight", "BF16", {H});
    j += "}";
    if (drop) {
        const std::string d = std::string("\"") + drop + "\":";
        const size_t at = j.find(d);
        if (at == std::string::npos) return {};
        const size_t close = j.find('}', at);   // entries are flat objects
        size_t begin = at, finish = close + 1;
        if (finish < j.size() && j[finish] == ',') ++finish;         // trailing comma
        else if (begin > 1 && j[begin - 1] == ',') --begin;          // last entry: leading comma
        j.erase(begin, finish - begin);
    }
    if (rename_from && rename_to) {
        const size_t at = j.find(std::string("\"") + rename_from + "\"");
        if (at == std::string::npos) return {};
        j.replace(at, strlen(rename_from) + 2, std::string("\"") + rename_to + "\"");
    }
    core::Json out;
    std::string err;
    if (!core::parse_json(j.data(), j.size(), out, err)) {
        std::fprintf(stderr, "manifest json: %s\n", err.c_str());
        return {};
    }
    return out;
}

Pack fake_pack(const core::Json& manifest) {
    Pack p;
    p.geo.n_embd = 256;
    p.geo.n_vocab = 512;
    p.geo.latent = 128;
    p.geo.n_ff_exp = 128;
    p.geo.n_expert = 4;
    p.geo.dspark_markov_rank = 256;
    p.geo.dspark_targets = {40, 41, 42};
    p.dspark_manifest = manifest;
    return p;
}

}  // namespace

int main(int argc, char** argv) {
    // ---- synthetic manifest: the contract's positive and negative cases
    {
        core::Json good = tiny_manifest(256, 128, 128, 4, 512);
        check(good.is_object(), "synthetic manifest parses");
        Pack p = fake_pack(good);
        Dspark d;
        std::string err;
        check(resolve_dspark(p, d, err), "good manifest resolves: " + err);
        if (!failures) {
            check(d.stages.size() == 3, "3 stages");
            check(d.stages[0].experts == 4 && d.stages[2].experts == 4, "4 experts per stage");
            check(d.stages[0].find("self_attn.o_proj.weight") != nullptr, "stage view by suffix");
            check(d.heads.markov_w1.shape.size() == 2 && d.heads.markov_w1.shape[0] == 256 &&
                      d.heads.markov_w1.shape[1] == 512,
                  "markov bottleneck is [rank, vocab]");
            check(d.heads.confidence_proj.shape[1] == 512, "confidence reads hidden + rank");
            check(d.heads.feature_proj.shape[0] == 256 && d.heads.feature_proj.shape[1] == 768,
                  "feature projection folds 3 stages");
        }
        Pack missing = fake_pack(tiny_manifest(256, 128, 128, 4, 512, "model.mtp.1.self_attn.o_proj.weight"));
        err.clear();
        check(!resolve_dspark(missing, d, err), "a missing stage tensor is refused");
        Pack unknown = fake_pack(tiny_manifest(256, 128, 128, 4, 512, nullptr,
                                               "model.mtp.norm.weight", "model.mtp.extra_head.weight"));
        err.clear();
        check(!resolve_dspark(unknown, d, err), "an unknown head is refused");
        Pack wrong = fake_pack(tiny_manifest(256, 128, 128, 4, 512, nullptr,
                                             "model.mtp.markov_head.markov_w1.weight",
                                             "model.mtp.0.markov_head.markov_w1.weight"));
        err.clear();
        check(!resolve_dspark(wrong, d, err), "a markov head inside a stage is refused");
    }

    // ---- the converted tiny pack end to end (open_pack enforces the contract itself)
    if (argc >= 2) {
        Pack p;
        std::string err;
        check(open_pack(argv[1], p, err), "open_pack enforces the drafter contract: " + err);
        if (failures) return 1;
        Dspark d;
        check(resolve_dspark(p, d, err), "tiny pack resolves: " + err);
        check(d.stages.size() == 3 && d.stages[0].experts == 4, "tiny drafter structure");
        check(d.heads.markov_w2.shape[0] == 512 && d.heads.markov_w2.shape[1] == 256,
              "tiny markov_w2 [vocab, rank]");
    }

    if (failures) {
        std::fprintf(stderr, "ernie55 dspark: %d check(s) failed\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ernie55 dspark: all checks passed\n");
    return 0;
}
