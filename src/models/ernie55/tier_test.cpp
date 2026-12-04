// src/models/ernie55/tier_test.cpp - the expert-tier planner: placement scenarios on a converted tiny
// pack (argv[1]) plus a synthetic Preview-scale pack (43 layers, 512 experts of ~6.37 MiB) that checks the
// 48 GB two-card + RAM plan the port is aimed at. Pure and host-only: no CUDA, no device memory.
#include "models/ernie55/tier.hpp"

#include <cstdio>
#include <string>

using namespace basalt::models::ernie55;
using basalt::models::deepseek41::policy::Place;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// A pack with n_moe MoE layers of n_expert experts of `blob` bytes each and a little dense weight.
Pack fake_pack(int n_moe, int n_expert, uint64_t blob) {
    Pack p;
    p.geo.n_expert = n_expert;
    p.experts.resize(n_moe);
    uint64_t off = 0;
    for (int i = 0; i < n_moe; ++i) {
        p.experts[i].layer = i + 1;
        p.experts[i].offset = off;
        p.experts[i].blob_bytes = blob;
        off += (uint64_t) n_expert * blob;
    }
    p.experts_range.bytes = off;
    TensorRef t;
    t.name = "token_embd.weight";
    t.bytes = 12345;
    p.tensors[t.name] = t;
    return p;
}

}  // namespace

int main(int argc, char** argv) {
    // ---- synthetic Preview-scale pack: 42 MoE layers x 512 experts, MXFP4 blobs
    {
        // blob = 2*ff*row(latent) + latent*row(ff) + 16, row(n) = n/32*17, latent = ff = 2048
        const uint64_t row = 2048 / 32 * 17;
        const uint64_t blob = 3 * 2048 * row + 16;
        check(blob == 6684688, "preview expert blob size");
        Pack p = fake_pack(42, 512, blob);
        // the 48 GB target: ~16 GiB of expert slots on each card, 96 GiB of RAM tier
        TierBudget b;
        b.main_vram = 16ull << 30;
        b.peer_vram = 16ull << 30;
        b.ram = 96ull << 30;
        TierPlan plan;
        std::string err;
        check(plan_tier(p, b, plan, err), "preview-scale plan: " + err);
        check(plan.moe_layers == 42 && plan.expert_bytes == 42 * 512 * blob, "preview expert total");
        check(plan.dense_bytes == 12345, "dense bytes");
        if (!failures) {
            const LayerPlan& lp = plan.layers[0];
            check(lp.main_slots == 61 && lp.peer_slots == 61 && lp.ram_slots == 367,
                  "preview slots per layer");
            check(lp.homes.main == 61 && lp.homes.peer == 61 && lp.homes.ram == 367 && lp.homes.file == 23,
                  "preview homes per layer");
            check(place_of(lp, 0, 0) == Place::Main && place_of(lp, 0, 60) == Place::Main,
                  "rank 0..60 on the main card");
            check(place_of(lp, 0, 61) == Place::Peer && place_of(lp, 0, 121) == Place::Peer,
                  "rank 61..121 on the second card");
            check(place_of(lp, 0, 122) == Place::Ram && place_of(lp, 0, 488) == Place::Ram,
                  "rank 122..488 pinned in RAM");
            check(place_of(lp, 0, 489) == Place::File && place_of(lp, 0, 511) == Place::File,
                  "rank 489..511 read from the pack file");
        }
    }

    // ---- policy edge cases on a small synthetic pack (4 experts, 2 layers)
    {
        Pack p = fake_pack(2, 4, 26128);
        TierPlan plan;
        std::string err;
        TierBudget b;
        check(!plan_tier(p, b, plan, err), "empty budget is refused");
        b.main_vram = 2 * 4 * 26128;   // all four experts of every layer on the main card
        check(plan_tier(p, b, plan, err), "all-main plan: " + err);
        check(plan.layers[0].homes.main == 4 && plan.layers[0].homes.ram == 0 &&
                  plan.layers[0].homes.file == 0,
              "all experts home on the main card");
        b = TierBudget{};
        b.ram = 2 * 26128;   // one RAM place per layer, nothing else: the rest stays in the file
        check(plan_tier(p, b, plan, err), "mostly-file plan: " + err);
        check(plan.layers[0].homes.main == 0 && plan.layers[0].homes.ram == 1 &&
                  plan.layers[0].homes.file == 3,
              "one RAM place, three file");
        b = TierBudget{};
        b.main_vram = 2 * 4 * 26128;
        b.ram = 2 * 4 * 26128;
        b.ram_cap = 8;   // RAM can take everything the cards would: the main card's slots are only copies
        check(plan_tier(p, b, plan, err), "copies-only plan: " + err);
        check(plan.layers[0].homes.main == 0 && plan.layers[0].homes.ram == 4,
              "roomy RAM makes the main card copies-only");
        check(place_of(plan.layers[0], 2, 0) == Place::Ram && place_of(plan.layers[0], 2, 2) == Place::Ram,
              "copies serve the head of the RAM tier");
        const std::string d = describe(plan);
        check(d.find("homes") != std::string::npos && d.find("layer  1") != std::string::npos,
              "describe reports the plan");
    }

    // ---- the converted tiny pack end to end
    if (argc >= 2) {
        Pack p;
        std::string err;
        check(open_pack(argv[1], p, err), "open_pack: " + err);
        if (failures) return 1;
        check(p.experts.size() == 2 && p.experts[0].blob_bytes == 26128, "tiny experts layout");
        TierBudget b;
        b.main_vram = 2 * 2 * 26128;   // two slots per layer on the main card
        b.ram = 2 * 26128;             // one RAM place per layer
        TierPlan plan;
        check(plan_tier(p, b, plan, err), "tiny plan: " + err);
        check(plan.moe_layers == 2 && plan.expert_bytes == 209024, "tiny expert total matches the layout");
        check(plan.layers[0].homes.main == 2 && plan.layers[0].homes.ram == 1 &&
                  plan.layers[0].homes.file == 1,
              "tiny homes: 2 main, 1 ram, 1 file");
        check(plan.layers[1].layer == 2, "tiny MoE layers are blk.1 and blk.2");
        check(place_of(plan.layers[0], 0, 0) == Place::Main && place_of(plan.layers[0], 0, 1) == Place::Main &&
                  place_of(plan.layers[0], 0, 2) == Place::Ram && place_of(plan.layers[0], 0, 3) == Place::File,
              "tiny placement by rank");
    }

    if (failures) {
        std::fprintf(stderr, "ernie55 tier: %d check(s) failed\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ernie55 tier: all checks passed\n");
    return 0;
}
