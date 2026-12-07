// src/models/ernie55/dspark.hpp - the DSpark drafter's structural contract: what the Preview's MTP drafter
// carries inside dspark/raw, resolved from the pack's manifest into typed, validated views. This is the
// fold's first piece: it pins the drafter's structure (3 stages, shared markov/confidence/feature heads)
// so the compute stage builds on checked ground instead of guessing at raw bytes.
//
// The structure below is grounded in the real checkpoint's safetensors headers (December 2026, shards
// 119-128 of baidu/ERNIE-5.5-Flash-Preview), not in llama.cpp PR #31925, which covers only the Base
// model's single NextN layer. Each of the 3 stages is a full HCA block WITHOUT the compressor plus the
// latent MoE, ending in the shared heads:
//   model.mtp.N.*            stage N = 0..2 (43-layer model: draft targets are layers 40-42)
//   model.mtp.markov_head    rank bottleneck over the vocab: markov_w1 [rank, vocab], markov_w2 [vocab, rank]
//   model.mtp.confidence_head.projection.weight   [1, n_embd + rank]
//   model.mtp.feature_projection / feature_norm   the 3 stages' features (3*n_embd) folded to n_embd
//   model.mtp.mhc_contract.*  the drafter's own hyper-connection head
//   model.mtp.norm.weight     the drafter's final norm
// The draft/verify SEMANTICS (block formation, noise token, markov/confidence chain, feature fold,
// target-layer convention) are not derivable from the checkpoint; they are grounded in the community
// DSpark driver that the official checkpoint validates against (llama.cpp PR #33875, acceptance 0.62-0.73
// on free-form text) and live in docs/models/ernie55-dspark-chain.md. This contract covers structure.
#pragma once

#include "models/ernie55/pack.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::ernie55 {

/// One tensor of the drafter, a view into the pack's dspark/raw section.
struct DsparkTensor {
    std::string name;                 ///< full checkpoint name (model.mtp.0.self_attn.o_proj.weight)
    std::string dtype;                ///< safetensors dtype (BF16, F32, F8_E4M3, F8_E8M0, I8)
    std::vector<int64_t> shape;
    uint64_t offset = 0, bytes = 0;   ///< inside dspark/raw
};

/// One MTP stage: an HCA block without the compressor, plus the latent MoE. `t` is keyed by the suffix
/// after "model.mtp.N." (e.g. "self_attn.o_proj.weight", "block_sparse_moe.experts.3.w1.weight").
struct DsparkStage {
    int index = 0;
    std::map<std::string, DsparkTensor> t;
    int experts = 0;   ///< resolved routed-expert count (must equal the main model's)
    const DsparkTensor* find(const std::string& suffix) const {
        auto it = t.find(suffix);
        return it == t.end() ? nullptr : &it->second;
    }
};

/// The heads all stages share.
struct DsparkHeads {
    DsparkTensor markov_w1, markov_w2;       ///< the markov bottleneck: [rank, vocab] and [vocab, rank]
    DsparkTensor confidence_proj;            ///< [1, n_embd + rank]
    DsparkTensor feature_norm;               ///< [n_embd]
    DsparkTensor feature_proj;               ///< [n_embd, 3*n_embd], FP8 with a scale pair
    DsparkTensor feature_proj_scale;         ///< the pair's F32 128x128 scale grid
    DsparkTensor hc_base, hc_scale, hc_fn;   ///< the drafter's hyper-connection head
    DsparkTensor norm;                       ///< the drafter's final norm [n_embd]
};

struct Dspark {
    std::vector<DsparkStage> stages;         ///< in stage order (0, 1, 2)
    DsparkHeads heads;
};

/// Resolves and validates the pack's drafter against the contract: every stage's full tensor set with the
/// dtypes the real checkpoint carries, expert counts and MXFP4 shapes matching the main geometry, stage
/// shapes consistent across stages, and the shared heads' shapes derived from the geometry (vocab, n_embd,
/// markov rank). False with `err` on the first violation. Pure: reads only the manifest and the geometry.
bool resolve_dspark(const Pack& p, Dspark& out, std::string& err);

}  // namespace basalt::models::ernie55
