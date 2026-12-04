// src/models/ernie55/tier.cpp - see tier.hpp.
#include "models/ernie55/tier.hpp"

#include <cinttypes>

namespace basalt::models::ernie55 {

using deepseek41::policy::Homes;
using deepseek41::policy::Place;

namespace {

void gibe(uint64_t bytes, char* out) {
    const double gib = (double) bytes / (1ull << 30);
    std::snprintf(out, 24, "%.2f GiB", gib);
}

}  // namespace

bool plan_tier(const Pack& p, const TierBudget& b, TierPlan& out, std::string& err) {
    out = TierPlan{};
    if (p.experts.empty()) {
        err = "the pack has no MoE layers";
        return false;
    }
    const Geometry& g = p.geo;
    const int n_moe = (int) p.experts.size();
    out.moe_layers = n_moe;
    for (const auto& kv : p.tensors) out.dense_bytes += kv.second.bytes;
    out.expert_bytes = p.experts_range.bytes;
    for (size_t i = 0; i < p.experts.size(); ++i) {
        const ExpertRow& row = p.experts[i];
        if (row.blob_bytes == 0) {
            err = "layer " + std::to_string(row.layer) + " has a zero expert blob";
            return false;
        }
        if (i && row.blob_bytes != p.experts[0].blob_bytes) {
            err = "mixed expert blob sizes are not supported (layer " + std::to_string(row.layer) + ")";
            return false;
        }
    }
    const uint64_t blob = p.experts[0].blob_bytes;
    if (blob * n_moe == 0 || (b.main_vram + b.peer_vram + b.ram) < blob * n_moe) {
        err = "the budget cannot hold one expert of every layer anywhere";
        return false;
    }
    out.layers.resize(n_moe);
    for (int i = 0; i < n_moe; ++i) {
        LayerPlan& lp = out.layers[i];
        lp.layer = p.experts[i].layer;
        lp.blob_bytes = blob;
        lp.offset = p.experts[i].offset;
        lp.main_slots = (int) (b.main_vram / ((uint64_t) n_moe * blob));
        lp.peer_slots = (int) (b.peer_vram / ((uint64_t) n_moe * blob));
        lp.ram_slots = (int) (b.ram / ((uint64_t) n_moe * blob));
        const int cap = b.ram_cap < 0 ? -1 : (int) (b.ram_cap > INT32_MAX ? INT32_MAX : b.ram_cap);
        lp.homes = deepseek41::policy::plan_homes(g.n_expert, lp.main_slots, lp.peer_slots, lp.ram_slots, cap);
    }
    return true;
}

Place place_of(const LayerPlan& lp, int copies, int r) {
    return deepseek41::policy::place_of_rank(lp.homes, copies, r);
}

std::string describe(const TierPlan& plan) {
    std::string s;
    char line[192], gib[24];
    gibe(plan.dense_bytes, gib);
    std::snprintf(line, sizeof line, "dense %s, ", gib);
    s += line;
    gibe(plan.expert_bytes, gib);
    std::snprintf(line, sizeof line, "experts %s over %d MoE layers\n", gib, plan.moe_layers);
    s += line;
    int main_h = 0, peer_h = 0, ram_h = 0, file_h = 0;
    for (const LayerPlan& lp : plan.layers) {
        main_h += lp.homes.main;
        peer_h += lp.homes.peer;
        ram_h += lp.homes.ram;
        file_h += lp.homes.file;
    }
    std::snprintf(line, sizeof line, "homes: main %d, peer %d, ram %d, file %d (experts over all layers)\n",
                  main_h, peer_h, ram_h, file_h);
    s += line;
    for (const LayerPlan& lp : plan.layers) {
        std::snprintf(line, sizeof line,
                      "layer %2d: slots main %d peer %d ram %d -> homes main %d peer %d ram %d file %d\n",
                      lp.layer, lp.main_slots, lp.peer_slots, lp.ram_slots, lp.homes.main, lp.homes.peer,
                      lp.homes.ram, lp.homes.file);
        s += line;
    }
    return s;
}

}  // namespace basalt::models::ernie55
