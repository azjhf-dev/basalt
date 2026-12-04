// src/models/ernie55/tier.hpp - the ERNIE 5.5 expert-tier plan: where the routed experts of every MoE
// layer live while a token runs (main card homes, second card homes, pinned RAM, the pack file), computed
// from the pack's own experts layout and a byte budget. The admission and placement rules are the
// architecture-neutral ones of deepseek41::policy (plan_homes / place_of_rank); this file turns an ernie55
// Pack and a budget into their inputs and carries the result. Pure and CUDA-free so a host test can drive
// it: the CUDA tier (promotions, bus fetches, the CPU pool) builds on this plan in a later iteration.
//
// Sizing facts the plan rests on: every expert of a layer is one MXFP4 blob of `blob_bytes` (gate | up |
// down rows + 16-byte tail) and every MoE layer of the Preview packs the same blob size, so slots are
// uniform. A "slot" holds one expert of one layer; per-layer slot counts divide the tier's bytes by the
// number of MoE layers. The default (MXFP4) build of the Preview is ~137 GiB of experts over 42 MoE layers
// (512 experts of ~6.37 MiB each) plus the dense weights, so the 48 GB two-card target always plans RAM
// and file tiers.
#pragma once

#include "models/deepseek41/tier_policy.hpp"
#include "models/ernie55/pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::ernie55 {

/// What the machine offers the experts. All bytes are for the experts alone: the caller subtracts the
/// dense weights and its own reserve first (dense_bytes of the plan says how much that is).
struct TierBudget {
    uint64_t main_vram = 0;   ///< main card bytes for expert slots through a prompt at full context
    uint64_t peer_vram = 0;   ///< second card bytes for expert slots (0: no second card)
    uint64_t ram = 0;         ///< RAM bytes for the pinned tier, above the machine's floor, right now
    int64_t ram_cap = -1;     ///< RAM places per layer the machine has whatever else runs (-1: uncapped)
};

/// One MoE layer's placement, in Pack::experts (packed) order.
struct LayerPlan {
    int layer = 0;                    ///< the model layer (blk.N)
    uint64_t blob_bytes = 0;          ///< one expert's MXFP4 blob
    uint64_t offset = 0;              ///< inside the experts section
    int main_slots = 0, peer_slots = 0, ram_slots = 0;   ///< what the budget affords this layer
    deepseek41::policy::Homes homes;  ///< where the layer's experts live, by routing-rank order
};

struct TierPlan {
    std::vector<LayerPlan> layers;
    uint64_t dense_bytes = 0;    ///< the pack's non-expert tensors (the gguf section), for the budget math
    uint64_t expert_bytes = 0;   ///< the whole experts section
    int moe_layers = 0;
};

/// Computes the tier plan of an opened pack under a budget. False with `err` on nonsense (no MoE layers, a
/// zero blob, a budget that cannot hold one slot anywhere).
bool plan_tier(const Pack& p, const TierBudget& b, TierPlan& out, std::string& err);

/// Where the expert at routing rank `r` of a layer lives (file order ranks until a routing-rank table
/// exists). `copies`: main card slots that are copies of the RAM tier when the layer has no main homes.
deepseek41::policy::Place place_of(const LayerPlan& lp, int copies, int r);

/// The plan as a report: per-tier totals, then one line per MoE layer.
std::string describe(const TierPlan& plan);

}  // namespace basalt::models::ernie55
