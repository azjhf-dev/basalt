// src/models/ernie55/dspark_ref_test.cpp - the DSpark draft-stage CPU reference against the numpy oracle
// (tools/convert/ernie55_ref_oracle.py's dspark section): same inputs, max relative difference must stay
// under the float32-accumulation noise the other suites see. Usage: dspark_ref_test PACK ORACLE_BIN
#include "models/ernie55/dspark_ref.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt::models::ernie55;
using basalt::models::ernie55::ref::Vec;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

struct Bin {
    std::vector<char> buf;
    size_t at = 0;
    template <typename T>
    void read(T* dst, size_t n) {
        std::memcpy(dst, buf.data() + at, n * sizeof(T));
        at += n * sizeof(T);
    }
    void skip(size_t bytes) { at += bytes; }
};

// the trunk ref_test's convention: |got - want| / (1 + |want|) (tolerances in the header comment there)
double max_rel_diff(const float* got, const float* want, size_t n) {
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
        const double r = std::fabs((double) got[i] - want[i]) / (1.0 + std::fabs((double) want[i]));
        if (r > worst) worst = r;
    }
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: dspark_ref_test PACK ORACLE_BIN\n");
        return 2;
    }
    Pack p;
    std::string err;
    check(open_pack(argv[1], p, err), "open_pack: " + err);
    if (failures) return 1;
    Dspark d;
    check(resolve_dspark(p, d, err), "resolve_dspark: " + err);
    ref::DstageAttn aw;
    ref::DstageMoe mw;
    check(ref::load_dstage_attn(p, d.stages[0], aw, err), "load_dstage_attn: " + err);
    check(ref::load_dstage_moe(p, d.stages[0], mw, err), "load_dstage_moe: " + err);
    if (failures) return 1;
    check((int) aw.vha.size() == p.geo.n_head * p.geo.n_head, "vha fold is [nh, nh]");
    check(mw.gate_inp.rows == 2 * p.geo.n_expert && mw.gate_inp.cols == p.geo.n_embd,
          "router stack is [2E, H]");
    check(aw.q_a.rows == p.geo.q_lora && aw.q_a.cols == p.geo.n_embd, "stage q_a shape");

    // the oracle bin: skip the trunk sections (hca, mla+idx, hc, moe, multimax), read the drafter's
    Bin b;
    {
        std::ifstream f(argv[2], std::ios::binary);
        b.buf.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    const int H = p.geo.n_embd;
    int T;
    b.read(&T, 1);
    b.skip((size_t) 2 * T * H * 4);   // hca
    b.read(&T, 1);
    b.skip((size_t) 2 * T * H * 4 + (size_t) T * T * 4);   // mla + idx
    b.read(&T, 1);
    b.skip((size_t) (4 * H + 4 + 4 + 16 + H + 4 * H + H) * T * 4);   // hc
    b.read(&T, 1);
    b.skip((size_t) 2 * T * H * 4);   // moe
    b.read(&T, 1);
    b.skip((size_t) 2 * T * 4);       // multimax
    int Td;
    b.read(&Td, 1);
    std::vector<float> xd((size_t) Td * H), want_attn((size_t) Td * H);
    b.read(xd.data(), xd.size());
    b.read(want_attn.data(), want_attn.size());
    int Tdm;
    b.read(&Tdm, 1);
    std::vector<float> xdm((size_t) Tdm * H), want_moe((size_t) Tdm * H);
    b.read(xdm.data(), xdm.size());
    b.read(want_moe.data(), want_moe.size());
    int Tc;
    b.read(&Tc, 1);
    const int V = p.geo.n_vocab;
    std::vector<float> feats((size_t) 3 * H), want_gfold(H), hidden((size_t) Tc * H),
        baseL((size_t) Tc * V), want_final((size_t) Tc * V), want_conf(Tc);
    b.read(feats.data(), feats.size());
    b.read(want_gfold.data(), want_gfold.size());
    b.read(hidden.data(), hidden.size());
    b.read(baseL.data(), baseL.size());
    int anchor;
    b.read(&anchor, 1);
    b.read(want_final.data(), want_final.size());
    b.read(want_conf.data(), want_conf.size());
    std::vector<int32_t> want_drafted((size_t) Tc - 1);
    b.read(want_drafted.data(), want_drafted.size());
    int Tb, anchor2;
    b.read(&Tb, 1);
    b.read(&anchor2, 1);
    std::vector<float> want_hidden((size_t) Tb * H), want_logits((size_t) Tb * V),
        want_final2((size_t) Tb * V), want_conf2(Tb);
    b.read(want_hidden.data(), want_hidden.size());
    b.read(want_logits.data(), want_logits.size());
    b.read(want_final2.data(), want_final2.size());
    b.read(want_conf2.data(), want_conf2.size());
    std::vector<int32_t> want_drafted2((size_t) Tb - 1);
    b.read(want_drafted2.data(), want_drafted2.size());

    std::vector<Vec> x(Td, Vec(H));
    for (int t = 0; t < Td; ++t)
        std::copy(xd.begin() + (size_t) t * H, xd.begin() + (size_t) (t + 1) * H, x[t].begin());
    std::vector<Vec> got = ref::dstage_attn(p.geo, aw, x, 0);
    std::vector<float> flat((size_t) Td * H);
    for (int t = 0; t < Td; ++t) std::copy(got[t].begin(), got[t].end(), flat.begin() + (size_t) t * H);
    const double d_attn = max_rel_diff(flat.data(), want_attn.data(), flat.size());
    check(d_attn < 1e-4, "draft-stage attention vs oracle, max rel " + std::to_string(d_attn));

    double d_moe = 0;
    for (int t = 0; t < Tdm; ++t) {
        Vec xt(H);
        std::copy(xdm.begin() + (size_t) t * H, xdm.begin() + (size_t) (t + 1) * H, xt.begin());
        Vec y = ref::dstage_moe(p, p.geo, d.stages[0], mw, xt, err);
        check(!y.empty(), "dstage_moe token " + std::to_string(t) + ": " + err);
        const double r = max_rel_diff(y.data(), want_moe.data() + (size_t) t * H, H);
        if (r > d_moe) d_moe = r;
    }
    check(d_moe < 5e-4, "draft-stage moe vs oracle, max rel " + std::to_string(d_moe));

    // the draft chain tail: feature fold, then the markov/confidence/multimax chain over one block
    ref::DchainHeads chw;
    check(ref::load_dchain_heads(p, d, chw, err), "load_dchain_heads: " + err);
    check(chw.markov_w1.rows == p.geo.dspark_markov_rank && chw.markov_w1.cols == V, "markov_w1 shape");
    check(chw.markov_w2.rows == V && chw.markov_w2.cols == p.geo.dspark_markov_rank, "markov_w2 shape");
    check((int) chw.conf_proj.size() == H + p.geo.dspark_markov_rank, "confidence_proj shape");
    check(chw.feature_proj.rows == H && chw.feature_proj.cols == 3 * H, "feature_projection shape");
    const Vec gfold = ref::feature_fold(p.geo, chw, feats);
    const double d_fold = max_rel_diff(gfold.data(), want_gfold.data(), gfold.size());
    check(d_fold < 1e-4, "feature fold vs oracle, max rel " + std::to_string(d_fold));
    const ref::DchainResult chain = ref::dstage_chain(p.geo, chw, hidden, baseL, anchor);
    const double d_final = max_rel_diff(chain.logits.w.data(), want_final.data(), want_final.size());
    check(d_final < 1e-4, "chain logits vs oracle, max rel " + std::to_string(d_final));
    const double d_conf = max_rel_diff(chain.conf.data(), want_conf.data(), want_conf.size());
    check(d_conf < 1e-5, "chain confidence vs oracle, max rel " + std::to_string(d_conf));
    check(chain.drafted == want_drafted, "chain drafted tokens diverge from the oracle's");

    // the full draft block end to end: embeddings -> 3 hc-wrapped stages -> head -> logits -> chain
    ref::DloopWeights lw;
    lw.stages.resize(d.stages.size());
    for (size_t s = 0; s < d.stages.size(); ++s)
        check(ref::load_dstage_block(p, d.stages[s], lw.stages[s], err),
              "load_dstage_block stage " + std::to_string(s) + ": " + err);
    check(ref::load_dloop_heads(p, d, lw, err), "load_dloop_heads: " + err);
    check(lw.hc_head.fn.rows == 4 && lw.hc_head.fn.cols == 4 * H, "mhc head fn shape");
    check(lw.stages[0].hc_attn.fn.rows == 24 && lw.stages[0].hc_attn.fn.cols == 4 * H,
          "stage hc mapping_proj transposed");
    check((int) lw.norm.size() == H, "drafter norm shape");
    ref::Mat tok_embd, lm_head;
    const TensorRef* te = p.find("token_embd.weight");
    const TensorRef* oh = p.find("output.weight");
    check(te != nullptr && oh != nullptr, "pack token_embd/output tensors");
    if (te && oh) {
        check(ref::read_mat(argv[1], *te, tok_embd, err), "read token_embd: " + err);
        check(ref::read_mat(argv[1], *oh, lm_head, err), "read output: " + err);
        check(tok_embd.rows == V && tok_embd.cols == H, "token_embd shape");
        check(lm_head.rows == V && lm_head.cols == H, "output head shape");
        const ref::DloopResult loop =
            ref::dstage_loop(p, p.geo, d, lw, tok_embd, lm_head, anchor2, 0, err);
        check(!loop.hidden.empty(), "dstage_loop: " + err);
        if (!loop.hidden.empty()) {
            std::vector<float> got_hidden((size_t) Tb * H);
            for (int t = 0; t < Tb; ++t)
                std::copy(loop.hidden[t].begin(), loop.hidden[t].end(),
                          got_hidden.begin() + (size_t) t * H);
            const double d_hidden = max_rel_diff(got_hidden.data(), want_hidden.data(), got_hidden.size());
            check(d_hidden < 2e-3, "loop hidden vs oracle, max rel " + std::to_string(d_hidden));
            const double d_logits = max_rel_diff(loop.logits.w.data(), want_logits.data(), want_logits.size());
            check(d_logits < 2e-3, "loop logits vs oracle, max rel " + std::to_string(d_logits));
            const double d_final2 =
                max_rel_diff(loop.chain.logits.w.data(), want_final2.data(), want_final2.size());
            check(d_final2 < 2e-3, "loop chain logits vs oracle, max rel " + std::to_string(d_final2));
            const double d_conf2 = max_rel_diff(loop.chain.conf.data(), want_conf2.data(), want_conf2.size());
            check(d_conf2 < 1e-4, "loop confidence vs oracle, max rel " + std::to_string(d_conf2));
            check(loop.chain.drafted == want_drafted2, "loop drafted tokens diverge from the oracle's");
            std::fprintf(stderr,
                         "draft loop vs oracle max rel |diff|: hidden %.3g  logits %.3g  chain %.3g\n",
                         d_hidden, d_logits, d_final2);
        }
    }

    std::fprintf(stderr, "draft stage vs oracle max rel |diff|: attn %.3g  moe %.3g  fold %.3g  chain %.3g\n",
                 d_attn, d_moe, d_fold, d_final);
    if (failures) {
        std::fprintf(stderr, "ernie55 dspark ref: %d check(s) failed\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ernie55 dspark ref: all checks passed\n");
    return 0;
}
