#!/usr/bin/env python3
"""A numpy oracle for the ERNIE 5.5 CPU-reference math (src/models/ernie55/ref.cpp).

An independent second implementation of one HCA layer and one MLA-DSA layer, written straight from the
documented semantics (ref.hpp's header comment) against the same converted pack. It reads the pack's gguf
section with the repo's own GGUF reader, dequantizes with the repo's ggufq, runs both layers in numpy, and
writes a binary oracle file (inputs + expected outputs) that ernie55_ref_test compares against:

    i32 Thca, f32 xh[Thca*H], f32 hca[Thca*H], i32 Tmla, f32 xm[Tmla*H], f32 mla[Tmla*H], f32 idx[Tmla*Tmla]
    i32 Thc, f32 streams[Thc*4*H], f32 pre[Thc*4], f32 post[Thc*4], f32 comb[Thc*16] (src-major),
    f32 hcin[Thc*H], f32 hcout[Thc*4*H], f32 head[Thc*H]
    i32 Tmoe, f32 xmoe[Tmoe*H], f32 moe[Tmoe*H]
    i32 V, f32 logits_in[V], f32 logits_out[V]

Usage: ernie55_ref_oracle.py PACK OUT_BIN
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ggufq  # noqa: E402
from model_file import ModelFile  # noqa: E402


class Pack:
    def __init__(self, path: str):
        mf = ModelFile(path)
        self.meta = json.loads(mf.read("meta"))["gguf_kv"]
        self.tensors = json.loads(mf.read("meta"))["tensors"]
        start, size = mf.section("gguf")
        with open(path, "rb") as f:
            f.seek(start)
            self.blob = f.read(size)

    def deq(self, name: str) -> np.ndarray:
        """Values as float32 in checkpoint layout: 2D -> [out, in], 1D -> [n]."""
        t = self.tensors[name]
        raw = np.frombuffer(self.blob[t["offset"]:t["offset"] + t["bytes"]], np.uint8)
        # float64 on purpose: the oracle is the exact side of the comparison (the C++ reference accumulates
        # in double); float32 BLAS matmuls would add noise the ref then "fails" against.
        v = ggufq.dequantize(raw, ggufq.GGMLQuantizationType[t["type"]]).astype(np.float64)
        return v.reshape(tuple(reversed(t["shape"])))


def rmsnorm(x, w, eps):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps) * w


def yarn_inv_freq(rot, base, freq_scale, n_ctx_orig, beta_fast, beta_slow):
    i = np.arange(rot // 2, dtype=np.float64)
    theta = base ** (-2.0 * i / rot)
    wavelen = 2 * np.pi / theta
    low, high = n_ctx_orig / beta_fast, n_ctx_orig / beta_slow
    out = theta.copy()
    mid = (wavelen >= low) & (wavelen <= high)
    smooth = (n_ctx_orig / wavelen[mid] - beta_slow) / (beta_fast - beta_slow)
    out[mid] = theta[mid] * (1 - smooth) + theta[mid] * freq_scale * smooth
    out[wavelen > high] = theta[wavelen > high] * freq_scale
    return out


def rope(x, off, pos, inv_freq):
    """Interleaved rope on x[..., off:off+2*len(inv_freq)], in place on the last axis."""
    ang = pos * inv_freq
    c, s = np.cos(ang), np.sin(ang)
    seg = x[..., off:off + 2 * len(inv_freq)].reshape(x.shape[:-1] + (-1, 2)).copy()
    out = np.empty_like(seg)
    out[..., 0] = seg[..., 0] * c - seg[..., 1] * s
    out[..., 1] = seg[..., 0] * s + seg[..., 1] * c
    x[..., off:off + 2 * len(inv_freq)] = out.reshape(x.shape[:-1] + (2 * len(inv_freq),))
    return x


def rope_back(x, off, pos, inv_freq):
    ang = pos * inv_freq
    c, s = np.cos(ang), np.sin(ang)
    seg = x[..., off:off + 2 * len(inv_freq)].reshape(x.shape[:-1] + (-1, 2)).copy()
    out = np.empty_like(seg)
    out[..., 0] = seg[..., 0] * c + seg[..., 1] * s
    out[..., 1] = -seg[..., 0] * s + seg[..., 1] * c
    x[..., off:off + 2 * len(inv_freq)] = out.reshape(x.shape[:-1] + (2 * len(inv_freq),))
    return x


def rope_neox(x, pos, inv_freq):
    rot = 2 * len(inv_freq)
    ang = pos * inv_freq
    c, s = np.cos(ang), np.sin(ang)
    a, b = x[..., :rot // 2].copy(), x[..., rot // 2:rot].copy()
    x[..., :rot // 2] = a * c - b * s
    x[..., rot // 2:rot] = a * s + b * c
    return x


def softmax_sink(scores, sink):
    """scores [...], scalar sink -> weights over the last axis; the sink only pads the denominator."""
    mx = np.maximum(scores.max(axis=-1, keepdims=True), sink)
    e = np.exp(scores - mx)
    den = e.sum(axis=-1, keepdims=True) + np.exp(sink - mx)
    return e / den


def hca_forward(pk, g, x):
    nh, hd, H = g["nh"], g["hd"], g["H"]
    ql, eps, win, ratio = g["q_lora"], g["eps"], g["window"], g["ratio"]
    og, ol, rot = g["o_groups"], g["o_lora"], g["rot"]
    pre = "blk.0."
    q_a, q_b = pk.deq(pre + "attn_q_a.weight"), pk.deq(pre + "attn_q_b.weight")
    kvw, o_a, o_b = pk.deq(pre + "attn_kv.weight"), pk.deq(pre + "attn_output_a.weight"), pk.deq(
        pre + "attn_output_b.weight")
    gatew = pk.deq(pre + "attn_gate.weight")
    ckv, cgate, ape = pk.deq(pre + "attn_compressor_kv.weight"), pk.deq(
        pre + "attn_compressor_gate.weight"), pk.deq(pre + "attn_compressor_ape.weight")
    qan, kvn, cn = pk.deq(pre + "attn_q_a_norm.weight"), pk.deq(pre + "attn_kv_a_norm.weight"), pk.deq(
        pre + "attn_compressor_norm.weight")
    sinks, vha = pk.deq(pre + "attn_sinks.weight"), pk.deq(pre + "attn_vha.weight")
    inv = yarn_inv_freq(rot, g["comp_base"], 1 / g["yarn_factor"], g["yarn_ctx"], g["beta_fast"], g["beta_slow"])
    off = hd - rot
    T = len(x)
    qr = rmsnorm(x @ q_a.T, qan, eps)
    q = (qr @ q_b.T).reshape(T, nh, hd)
    q = q / np.sqrt(np.mean(q**2, axis=-1, keepdims=True) + eps)
    for t in range(T):
        rope(q[t], off, t, inv)
    kv = rmsnorm(x @ kvw.T, kvn, eps)
    for t in range(T):
        rope(kv[t:t + 1], off, t, inv)
    skv = x @ ckv.T
    ssc = x @ cgate.T + ape[np.arange(T) % ratio]
    nb = T // ratio
    comp = np.zeros((nb, hd), np.float64)
    for b in range(nb):
        w = np.exp(ssc[b * ratio:(b + 1) * ratio] - ssc[b * ratio:(b + 1) * ratio].max(axis=0, keepdims=True))
        w /= w.sum(axis=0, keepdims=True)
        comp[b] = (w * skv[b * ratio:(b + 1) * ratio]).sum(axis=0)
    comp = rmsnorm(comp, cn, eps)
    for b in range(nb):
        rope(comp[b:b + 1], off, (b + 1) * ratio - 1, inv)
    out = np.zeros((T, H), np.float64)
    scale = 1 / np.sqrt(hd)
    for t in range(T):
        j0 = max(0, t - win + 1)
        keys = np.concatenate([kv[j0:t + 1], comp[:t // ratio]])
        s = (q[t] @ keys.T) * scale
        p = np.stack([softmax_sink(s[h], sinks[h]) for h in range(nh)])
        heads = p @ keys
        for h in range(nh):
            rope_back(heads[h:h + 1], off, t, inv)
        heads = np.einsum("hg,gd->hd", vha, heads)
        gate = 1 / (1 + np.exp(-(qr[t] @ gatew.T)))
        oa = np.zeros(og * ol)
        for gg in range(og):
            sl = heads[gg * (nh // og):(gg + 1) * (nh // og)].reshape(-1)
            oa[gg * ol:(gg + 1) * ol] = (o_a[gg * ol:(gg + 1) * ol] @ sl) * gate[gg * ol:(gg + 1) * ol]
        out[t] = o_b @ oa
    return out


def mla_forward(pk, g, x):
    nh, H, ql = g["nh"], g["H"], g["q_lora"]
    nope, rot, kl, v, eps = g["nope"], g["rot"], g["kv_lora"], g["mla_v"], g["eps"]
    idh, idd = g["idx_heads"], g["idx_dim"]
    pre = "blk.2."
    q_a, q_b = pk.deq(pre + "attn_q_a.weight"), pk.deq(pre + "attn_q_b.weight")
    kv_a, kv_b, ow = pk.deq(pre + "attn_kv_a_mqa.weight"), pk.deq(pre + "attn_kv_b.weight"), pk.deq(
        pre + "attn_output.weight")
    gatew = pk.deq(pre + "attn_gate.weight")
    qan, kvan = pk.deq(pre + "attn_q_a_norm.weight"), pk.deq(pre + "attn_kv_a_norm.weight")
    sinks, vha = pk.deq(pre + "attn_sinks.weight"), pk.deq(pre + "attn_vha.weight")
    iw, iqb, iproj = pk.deq(pre + "indexer.attn_k.weight"), pk.deq(pre + "indexer.attn_q_b.weight"), pk.deq(
        pre + "indexer.proj.weight")
    knw, knb = pk.deq(pre + "indexer.k_norm.weight"), pk.deq(pre + "indexer.k_norm.bias")
    inv = g["rope_base"] ** (-2.0 * np.arange(rot // 2) / rot)
    T = len(x)
    q_c = rmsnorm(x @ q_a.T, qan, eps)
    gate = 1 / (1 + np.exp(-(q_c @ gatew.T)))
    q = (q_c @ q_b.T).reshape(T, nh, nope + rot)
    kvf = x @ kv_a.T
    kv_c = rmsnorm(kvf[:, :kl], kvan, eps)
    # q_pe / k_pe: plain interleaved rope at rope_theta, no YaRN
    q_pe = q[:, :, nope:].copy()
    for t in range(T):
        rope(q_pe[t], 0, t, inv)
    k_pe = kvf[:, kl:].copy()
    for t in range(T):
        rope(k_pe[t:t + 1], 0, t, inv)
    kb = kv_b.reshape(nh, nope + v, kl)
    q_abs = np.einsum("thn,hnc->thc", q[:, :, :nope], kb[:, :nope])
    Q = np.concatenate([q_abs, q_pe], axis=-1)
    K = np.concatenate([kv_c, k_pe], axis=-1)
    scale = 1 / np.sqrt(nope + rot)
    out = np.zeros((T, H), np.float64)
    for t in range(T):
        s = (Q[t] @ K[:t + 1].T) * scale
        p = np.stack([softmax_sink(s[h], sinks[h]) for h in range(nh)])
        a = p @ kv_c[:t + 1]
        heads = np.einsum("hvc,hc->hv", kb[:, nope:], a)
        heads = np.einsum("hg,gd->hd", vha, heads)
        out[t] = ow @ (heads.reshape(-1) * gate[t])
    # indexer
    ik = x @ iw.T
    mean = ik.mean(axis=-1, keepdims=True)
    var = ik.var(axis=-1, keepdims=True)
    ik = (ik - mean) / np.sqrt(var + 1e-6) * knw + knb
    iq = (q_c @ iqb.T).reshape(T, idh, idd)
    for t in range(T):
        rope_neox(ik[t:t + 1], t, inv)
        rope_neox(iq[t], t, inv)
    wproj = (x @ iproj.T) / np.sqrt(idd * idh)
    scores = np.full((T, T), -np.inf)
    for t in range(T):
        rel = np.maximum(iq[t] @ ik[:t + 1].T, 0.0)
        scores[t, :t + 1] = (rel * wproj[t, :, None]).sum(axis=0)
    return out, scores


KVALUES_FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


def mxfp4_rows(buf: bytes, rows: int, cols: int) -> np.ndarray:
    """Dequantize ggml MXFP4 rows: 17-byte blocks {E8M0 e, 16 nibbles}; d = 2^(e-128), low nibble j, high j+16."""
    nb = cols // 32
    b = np.frombuffer(buf, np.uint8).reshape(rows, nb, 17)
    d = np.exp2(b[:, :, 0].astype(np.float64) - 128).astype(np.float32)
    qs = b[:, :, 1:17]
    out = np.empty((rows, nb, 32), dtype=np.float32)
    out[:, :, :16] = KVALUES_FP4[qs & 0x0F] * d[:, :, None]
    out[:, :, 16:] = KVALUES_FP4[qs >> 4] * d[:, :, None]
    return out.reshape(rows, cols)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def situ_gate(v, beta):
    return beta * np.tanh(v / beta) * sigmoid(v)


def situ_up(v, lb):
    return lb * np.tanh(v / lb) if lb > 0 else v


class Experts:
    """The pack's experts section: per-MoE-layer MXFP4 blobs, gate | up | down rows + 16-byte tail."""

    def __init__(self, mf, path: str):
        self.layout = {}
        for line in mf.read("experts.layout").decode().splitlines():
            if line.strip() and not line.startswith("#"):
                p = line.split()
                self.layout[int(p[0])] = (int(p[3]), int(p[4]))
        start, size = mf.section("experts")
        with open(path, "rb") as f:
            f.seek(start)
            self.blob = f.read(size)

    def mat(self, layer: int, e: int, role: int, ff: int, lat: int) -> np.ndarray:
        """role 0 gate, 1 up, 2 down; returns [out, in] float32."""
        off, blob = self.layout[layer]
        rb_lat, rb_ff = lat // 32 * 17, ff // 32 * 17
        rows, cols, rb = (lat, ff, rb_ff) if role == 2 else (ff, lat, rb_lat)
        base = off + e * blob + (0 if role == 0 else ff * rb_lat if role == 1 else 2 * ff * rb_lat)
        return mxfp4_rows(self.blob[base:base + rows * rb], rows, cols)


def hc_mixes(g, fn, scale, base, streams):
    """streams [4, H] -> pre [4], post [4], comb [4, 4] (src-major: comb[src, dst])."""
    flat = streams.reshape(-1)
    rms = np.sqrt(np.mean(flat.astype(np.float64) ** 2)) + g["eps"]
    mixes = fn @ flat / rms
    pre = sigmoid(mixes[0:4] * scale[0] + base[0:4]) + g["hc_eps"]
    post = 2 * sigmoid(mixes[4:8] * scale[1] + base[4:8])
    comb = (mixes[8:24] * scale[2] + base[8:24]).reshape(4, 4)  # [src, dst]
    comb = comb - comb.max(axis=1, keepdims=True)
    comb = np.exp(comb)
    comb = comb / comb.sum(axis=1, keepdims=True)  # softmax over dst per src
    comb = comb + g["hc_eps"]
    comb = comb / (comb.sum(axis=0, keepdims=True) + g["hc_eps"])  # over src per dst
    for _ in range(g["sinkhorn"] - 1):
        comb = comb / (comb.sum(axis=1, keepdims=True) + g["hc_eps"])
        comb = comb / (comb.sum(axis=0, keepdims=True) + g["hc_eps"])
    return pre.astype(np.float32), post.astype(np.float32), comb.astype(np.float32)


def hc_post_combine(x, residual, post, comb):
    """x [H], residual [4, H], comb [src, dst] -> out [4, H]."""
    return post[:, None] * x[None, :] + np.einsum("sd,sh->dh", comb, residual)


def hc_head(g, fn, scale, base, streams):
    flat = streams.reshape(-1)
    flat = flat / np.sqrt(np.mean(flat.astype(np.float64) ** 2) + g["eps"])
    pre = sigmoid((fn @ flat) * scale[0] + base) + g["hc_eps"]
    return (pre[:, None] * streams).sum(axis=0)


def moe_forward(pk, ex, g, layer, x):
    pre = f"blk.{layer}."
    ne, nk, lat, ff = g["n_expert"], g["n_used"], g["latent"], g["ff"]
    gate = pk.deq(pre + "ffn_gate_inp.weight")
    probs = sigmoid(gate[:ne] @ x) + sigmoid(gate[ne:] @ x)
    bias = pk.deq(pre + "exp_probs_b.bias")
    escale = pk.deq(pre + "exp_scale.weight")
    sel = np.argsort(-(probs + bias), kind="stable")[:nk]
    w_sum = max(probs[sel].sum(), 1e-20)
    routed = pk.deq(pre + "ffn_latent_down.weight") @ x
    acc = np.zeros(lat, dtype=np.float64)
    for e in sel:
        act = situ_gate(ex.mat(layer, int(e), 0, ff, lat) @ routed, g["situ_beta"]) * situ_up(
            ex.mat(layer, int(e), 1, ff, lat) @ routed, g["situ_lb"])
        acc += probs[e] * escale[e] / w_sum * (ex.mat(layer, int(e), 2, ff, lat) @ act)
    acc = rmsnorm(acc.astype(np.float32), pk.deq(pre + "ffn_latent_norm.weight"), g["eps"])
    out = pk.deq(pre + "ffn_latent_up.weight") @ acc
    act = situ_gate(pk.deq(pre + "ffn_gate_shexp.weight") @ x, g["situ_beta"]) * situ_up(
        pk.deq(pre + "ffn_up_shexp.weight") @ x, g["situ_lb"])
    return out + pk.deq(pre + "ffn_down_shexp.weight") @ act


def multimax(mm, logits):
    r, t = mm[:4], mm[4:]
    l = logits
    return (l + t[0] * np.maximum(r[0] - l, 0) + t[1] * np.maximum(l - r[1], 0) +
            t[2] * np.maximum(r[2] - l, 0) ** 2 + t[3] * np.maximum(l - r[3], 0) ** 2)


def main(pack_path: str, out_path: str):
    pk = Pack(pack_path)
    A = "ernie55."
    m = pk.meta
    g = dict(H=int(m[A + "embedding_length"]), nh=int(m[A + "attention.head_count"]),
             hd=int(m[A + "attention.key_length"]), q_lora=int(m[A + "attention.q_lora_rank"]),
             kv_lora=int(m[A + "attention.kv_lora_rank"]), eps=float(m[A + "attention.layer_norm_rms_epsilon"]),
             window=int(m[A + "attention.sliding_window"]), ratio=128,
             o_groups=int(m[A + "attention.output_group_count"]),
             o_lora=int(m[A + "attention.output_lora_rank"]), rot=int(m[A + "rope.dimension_count"]),
             comp_base=float(m[A + "attention.compress_rope_freq_base"]),
             yarn_factor=float(m[A + "rope.scaling.factor"]),
             beta_fast=float(m[A + "rope.scaling.beta_fast"]),
             beta_slow=float(m[A + "rope.scaling.beta_slow"]),
             yarn_ctx=int(m[A + "rope.scaling.original_context_length"]),
             rope_base=float(m[A + "rope.freq_base"]),
             nope=int(m[A + "attention.key_length_mla"]) - int(m[A + "rope.dimension_count"]),
             mla_v=int(m[A + "attention.value_length_mla"]),
             idx_heads=int(m[A + "attention.indexer.head_count"]),
             idx_dim=int(m[A + "attention.indexer.key_length"]))
    rng = np.random.default_rng(42)
    Th, Tm = 200, 64
    xh = rng.standard_normal((Th, g["H"]))
    xm = rng.standard_normal((Tm, g["H"]))
    hca = hca_forward(pk, g, xh)
    mla, idx = mla_forward(pk, g, xm)
    # mHC (layer 0 attn weights), latent MoE (layer 1), MultiMax
    ex = Experts(ModelFile(pack_path), pack_path)
    g.update(hc_eps=float(m[A + "hyper_connection.epsilon"]), sinkhorn=int(m[A + "hyper_connection.sinkhorn_iterations"]),
             n_expert=int(m[A + "expert_count"]), n_used=int(m[A + "expert_used_count"]),
             latent=int(m[A + "expert_latent_length"]), ff=int(m[A + "expert_feed_forward_length"]),
             situ_beta=float(m[A + "activation.situ_beta"]), situ_lb=float(m[A + "activation.situ_linear_beta"]),
             mm=np.array(m[A + "logit_multimax"], dtype=np.float32))
    Thc, Tmoe, V = 8, 6, 1024
    streams = rng.standard_normal((Thc, 4, g["H"]))
    fn = pk.deq("blk.0.hc_attn_fn.weight")
    scale = pk.deq("blk.0.hc_attn_scale.weight")
    base = pk.deq("blk.0.hc_attn_base.weight")
    hfn = pk.deq("output_hc_fn.weight")
    hscale = pk.deq("output_hc_scale.weight")
    hbase = pk.deq("output_hc_base.weight")
    pres, posts, combs, hcins, hcouts, heads = [], [], [], [], [], []
    for t in range(Thc):
        pre_, post_, comb_ = hc_mixes(g, fn, scale, base, streams[t])
        pres.append(pre_)
        posts.append(post_)
        combs.append(comb_)
        hcins.append((pre_[:, None] * streams[t]).sum(axis=0))
        hcouts.append(hc_post_combine(hcins[t], streams[t], post_, comb_))
        heads.append(hc_head(g, hfn, hscale, hbase, streams[t]))
    xmoe = rng.standard_normal((Tmoe, g["H"]))
    moe = np.stack([moe_forward(pk, ex, g, 1, xmoe[t]) for t in range(Tmoe)])
    logits = rng.standard_normal(V) * 8
    lout = multimax(g["mm"], logits)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<i", Th))
        f.write(xh.astype("<f4").tobytes())
        f.write(hca.astype("<f4").tobytes())
        f.write(struct.pack("<i", Tm))
        f.write(xm.astype("<f4").tobytes())
        f.write(mla.astype("<f4").tobytes())
        f.write(idx.astype("<f4").tobytes())
        f.write(struct.pack("<i", Thc))
        f.write(streams.astype("<f4").tobytes())
        f.write(np.stack(pres).astype("<f4").tobytes())
        f.write(np.stack(posts).astype("<f4").tobytes())
        f.write(np.stack(combs).astype("<f4").tobytes())
        f.write(np.stack(hcins).astype("<f4").tobytes())
        f.write(np.stack(hcouts).astype("<f4").tobytes())
        f.write(np.stack(heads).astype("<f4").tobytes())
        f.write(struct.pack("<i", Tmoe))
        f.write(xmoe.astype("<f4").tobytes())
        f.write(moe.astype("<f4").tobytes())
        f.write(struct.pack("<i", V))
        f.write(logits.astype("<f4").tobytes())
        f.write(lout.astype("<f4").tobytes())
    print(f"oracle written: hca {hca.shape}, mla {mla.shape}, idx {idx.shape}, hc {Thc}, moe {moe.shape}, "
          f"multimax {V} -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
