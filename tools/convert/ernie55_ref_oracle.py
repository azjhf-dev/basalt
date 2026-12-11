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
    i32 Td, f32 xd[Td*H], f32 dattn[Td*H], i32 Tdm, f32 xdm[Tdm*H], f32 dmoe[Tdm*H]  (draft stage 0)
    i32 Tc, f32 feats[3*H], f32 gfold[H], f32 hidden[Tc*H], f32 baseL[Tc*vocab], i32 anchor,
    f32 finalL[Tc*vocab], f32 conf[Tc], i32 drafted[Tc-1]  (the draft chain tail)
    i32 Tb, i32 anchor2, f32 dhidden[Tb*H], f32 dlogits[Tb*vocab], f32 dfinal[Tb*vocab], f32 dconf[Tb],
    i32 ddrafted[Tb-1]  (the full draft block end to end)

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


E4M3_TABLE = None


def e4m3_table():
    global E4M3_TABLE
    if E4M3_TABLE is None:
        t = np.zeros(256, dtype=np.float64)
        for v in range(256):
            sgn, e, m_ = v >> 7, (v >> 3) & 15, v & 7
            val = np.exp2(-6.0) * (m_ / 8) if e == 0 else np.exp2(e - 7) * (1 + m_ / 8)
            t[v] = -val if sgn else val
        E4M3_TABLE = t
    return E4M3_TABLE


class Dspark:
    """The pack's raw drafter section: manifest + dspark/raw bytes, dequantized on demand."""

    def __init__(self, mf, path: str):
        self.manifest = json.loads(mf.read("dspark/manifest.json"))
        start, size = mf.section("dspark/raw")
        with open(path, "rb") as f:
            f.seek(start)
            self.blob = f.read(size)

    def raw(self, name: str) -> bytes:
        e = self.manifest[name]
        return self.blob[e["offset"]:e["offset"] + e["bytes"]]

    def shape(self, name: str):
        return self.manifest[name]["shape"]

    def bf16(self, name: str) -> np.ndarray:
        e = self.manifest[name]
        u = np.frombuffer(self.raw(name), "<u2").astype(np.uint32) << 16
        return u.view(np.float32).astype(np.float64).reshape(e["shape"])

    def f32(self, name: str) -> np.ndarray:
        e = self.manifest[name]
        return np.frombuffer(self.raw(name), "<f4").astype(np.float64).reshape(e["shape"])

    def fp8(self, name: str) -> np.ndarray:
        """FP8 E4M3 + F32 128x128 scale grid -> float64 [rows, cols]."""
        rows, cols = self.manifest[name]["shape"]
        sc_name = name[:-7] + ".weight_scale_inv" if name.endswith(".weight") else name + "_scale_inv"
        if sc_name not in self.manifest:
            sc_name = name + "_scale_inv"
        codes = np.frombuffer(self.raw(name), np.uint8).reshape(rows, cols)
        scales = np.frombuffer(self.raw(sc_name), "<f4").astype(np.float64)
        br, bc = (rows + 127) // 128, (cols + 127) // 128
        scales = scales.reshape(br, bc)
        grid = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:rows, :cols]
        return e4m3_table()[codes] * grid

    def mxfp4(self, name: str) -> np.ndarray:
        """Checkpoint MXFP4 (I8 pairs + E8M0 scales) -> float64 [rows, cols]."""
        rows, half = self.manifest[name]["shape"]
        cols = half * 2
        codes = np.frombuffer(self.raw(name), np.uint8).reshape(rows, half)
        scales = np.frombuffer(self.raw(name + "_scale_inv"), np.uint8).reshape(rows, cols // 32)
        # the doubled E2M1 table with 2^(s-128) matches the repacked experts section (dequantize_mxfp4)
        d = np.exp2(scales.astype(np.float64) - 128)
        out = np.empty((rows, cols), dtype=np.float64)
        nib = np.empty((rows, cols), np.uint8)
        nib[:, 0::2] = codes & 15
        nib[:, 1::2] = codes >> 4
        val = KVALUES_FP4[nib].astype(np.float64)
        for b in range(cols // 32):
            out[:, b * 32:(b + 1) * 32] = val[:, b * 32:(b + 1) * 32] * d[:, b:b + 1]
        return out


def dstage_attn(g, ds, x, pos0=0, stage=0, causal=True, ring_lat=None, ring_pos=None):
    """One draft stage's compressor-free HCA block (mirrors ref::dstage_attn/_block/_windowed).
    causal=False is the grounded draft semantics: block-uniform, every query attends to every block key.
    With ring_lat/ring_pos (the [slots][hd] latent ring and per-slot positions, -1 = empty), every query
    additionally sees every LIVE ring entry (ref::dstage_attn_windowed); no window cut, the ring's
    capacity enforces recency."""
    nh, hd, H = g["nh"], g["hd"], g["H"]
    ql, eps, win = g["q_lora"], g["eps"], g["window"]
    og, ol, rot = g["o_groups"], g["o_lora"], g["rot"]
    m = f"model.mtp.{stage}."
    q_a, q_b = ds.fp8(m + "self_attn.linear_q_down_proj.weight"), ds.fp8(m + "self_attn.linear_q_up_proj.weight")
    kvw, o_a, o_b = ds.fp8(m + "self_attn.linear_kv_proj.weight"), ds.fp8(m + "self_attn.linear_o_group_proj"),         ds.fp8(m + "self_attn.o_proj.weight")
    gatew = ds.fp8(m + "self_attn.gate_proj.weight")
    qan, kvn = ds.bf16(m + "self_attn.q_layernorm.weight"), ds.bf16(m + "self_attn.kv_layernorm.weight")
    sinks = ds.f32(m + "self_attn.core_attention.attn_sink")
    U, V = ds.bf16(m + "self_attn.vha_postmix_U"), ds.bf16(m + "self_attn.vha_postmix_V")
    vha = np.eye(nh) + V @ U.T
    inv = yarn_inv_freq(rot, g["comp_base"], 1 / g["yarn_factor"], g["yarn_ctx"], g["beta_fast"], g["beta_slow"])
    off = hd - rot
    T = len(x)
    qr = rmsnorm(x @ q_a.T, qan, eps)
    q = (qr @ q_b.T).reshape(T, nh, hd)
    q = q / np.sqrt(np.mean(q**2, axis=-1, keepdims=True) + eps)
    for t in range(T):
        rope(q[t], off, pos0 + t, inv)
    kv = rmsnorm(x @ kvw.T, kvn, eps)
    for t in range(T):
        rope(kv[t:t + 1], off, pos0 + t, inv)
    out = np.zeros((T, H), np.float64)
    scale = 1 / np.sqrt(hd)
    for t in range(T):
        j0 = max(0, t - win + 1) if causal else 0
        keys = kv[j0:t + 1] if causal else kv
        if ring_lat is not None and not causal:
            live = ring_lat[np.asarray(ring_pos) >= 0]
            if len(live):
                keys = np.vstack([live, keys])
        s = (q[t] @ keys.T) * scale
        p = np.stack([softmax_sink(s[h], sinks[h]) for h in range(nh)])
        heads = p @ keys
        for h in range(nh):
            rope_back(heads[h:h + 1], off, pos0 + t, inv)
        heads = np.einsum("hg,gd->hd", vha, heads)
        gate = 1 / (1 + np.exp(-(qr[t] @ gatew.T)))
        oa = np.zeros(og * ol)
        for gg in range(og):
            sl = heads[gg * (nh // og):(gg + 1) * (nh // og)].reshape(-1)
            oa[gg * ol:(gg + 1) * ol] = (o_a[gg * ol:(gg + 1) * ol] @ sl) * gate[gg * ol:(gg + 1) * ol]
        out[t] = o_b @ oa
    return out


def feature_fold(g, ds, feats):
    """g = rmsnorm(feature_projection @ feats, feature_norm) (mirrors ref::feature_fold)."""
    fp = ds.fp8("model.mtp.feature_projection.weight")
    fn = ds.bf16("model.mtp.feature_norm.weight")
    return rmsnorm(fp @ feats, fn, g["eps"])


def dstage_chain(g, ds, hidden, base, anchor: int):
    """The draft chain tail over one block (mirrors ref::dstage_chain): per-position markov bias,
    confidence head, multimax with masked_fill semantics, in-chain argmax conditioning."""
    w1 = ds.bf16("model.mtp.markov_head.markov_w1.weight")  # [R, V]
    w2 = ds.bf16("model.mtp.markov_head.markov_w2.weight")  # [V, R]
    confw = ds.bf16("model.mtp.confidence_head.projection.weight").reshape(-1)  # [H + R]
    T = len(hidden)
    prev = anchor
    final = np.zeros_like(base)
    conf = np.zeros(T)
    drafted = np.zeros(T - 1, np.int32)
    for i in range(T):
        mvec = w1[:, prev]
        col = base[i] + w2 @ mvec
        conf[i] = 1 / (1 + np.exp(-(confw @ np.concatenate([hidden[i], mvec]))))
        clamped = np.clip(col, -1e30, 1e30)
        mm = multimax(g["mm"], clamped) + (col - clamped)
        final[i] = mm
        if i + 1 < T:
            prev = int(np.argmax(mm))
            drafted[i] = prev
    return final, conf, drafted


def dstage_hc(g, ds, stage: int, kind: str):
    """One stage's hyper-connection weights: (fn [24, 4H], scale [3], base [24]); mapping_proj stored
    [4H, 24], transposed here (mirrors load_hc_raw)."""
    m = f"model.mtp.{stage}.{kind}_hyper_connection."
    mp = ds.f32(m + "mapping_proj.weight")
    scale = np.array([ds.f32(m + "alpha_pre")[0], ds.f32(m + "alpha_post")[0], ds.f32(m + "alpha_res")[0]])
    return mp.T.copy(), scale, ds.f32(m + "bias")


def dstage_loop(g, ds, pk, anchor: int, pos0=0, ring_lats=None, ring_poss=None):
    """The full draft block (mirrors ref::dstage_loop): [anchor, noise x (B-1)] through the target
    embeddings, 3 hc-wrapped stages with block-uniform attention, mhc head + norm, lm_head. With
    ring_lats/ring_poss (per-stage latent rings), each stage's attention runs windowed."""
    B, H = g["block"], g["H"]
    emb, lm = pk.deq("token_embd.weight"), pk.deq("output.weight")
    streams = [np.stack([emb[anchor if t == 0 else g["noise"]].astype(np.float64)] * 4) for t in range(B)]
    for s in range(3):
        fn, scale, base = dstage_hc(g, ds, s, "self_attention")
        an = ds.bf16(f"model.mtp.{s}.input_layernorm.weight")
        mixes = [hc_mixes(g, fn, scale, base, streams[t]) for t in range(B)]
        xs = np.stack([
            rmsnorm((mixes[t][0][:, None] * streams[t]).sum(axis=0), an, g["eps"]) for t in range(B)
        ])
        y = dstage_attn(g, ds, xs, pos0, stage=s, causal=False,
                        ring_lat=None if ring_lats is None else ring_lats[s],
                        ring_pos=None if ring_poss is None else ring_poss[s])
        streams = [hc_post_combine(y[t], streams[t], mixes[t][1], mixes[t][2]) for t in range(B)]
        fn, scale, base = dstage_hc(g, ds, s, "mlp")
        fnorm = ds.bf16(f"model.mtp.{s}.post_attention_layernorm.weight")
        mixes = [hc_mixes(g, fn, scale, base, streams[t]) for t in range(B)]
        ys = [
            dstage_moe(g, ds, s,
                       rmsnorm((mixes[t][0][:, None] * streams[t]).sum(axis=0), fnorm, g["eps"]))
            for t in range(B)
        ]
        streams = [hc_post_combine(ys[t], streams[t], mixes[t][1], mixes[t][2]) for t in range(B)]
    hfn = ds.f32("model.mtp.mhc_contract.hc_head_fn").T.copy()
    hscale, hbase = ds.f32("model.mtp.mhc_contract.hc_head_scale"), ds.f32("model.mtp.mhc_contract.hc_head_base")
    dnorm = ds.bf16("model.mtp.norm.weight")
    hidden = np.stack([
        rmsnorm(hc_head(g, hfn, hscale, hbase, streams[t]), dnorm, g["eps"]) for t in range(B)
    ])
    return hidden, np.stack([lm @ hidden[t] for t in range(B)])


def dstage_moe(g, ds, stage: int, x):
    """One token through a draft stage's latent MoE + shared expert (mirrors ref::dstage_moe)."""
    m = f"model.mtp.{stage}."
    ne, H, lat, ff = g["n_expert"], g["H"], g["latent"], g["ff"]
    g0, g1 = ds.bf16(m + "block_sparse_moe.gate.weight"), ds.bf16(m + "block_sparse_moe.gate.weight_1")
    probs_b = ds.f32(m + "block_sparse_moe.e_score_correction_bias")
    exp_scale = ds.f32(m + "block_sparse_moe.gate.routed_scaling_factor_param")
    lat_down = ds.fp8(m + "block_sparse_moe.fc1_latent_proj.weight")
    lat_norm = ds.bf16(m + "block_sparse_moe.latent_norm.weight")
    lat_up = ds.fp8(m + "block_sparse_moe.fc2_latent_proj.weight")
    sh1, sh3, sh2 = (ds.fp8(m + f"block_sparse_moe.shared_experts.{r}.weight") for r in ("w1", "w3", "w2"))
    probs = sigmoid(x @ g0.T) + sigmoid(x @ g1.T)
    sel = np.argsort(-(probs + probs_b), kind="stable")[: g["n_used"]]
    w_sum = max(probs[sel].sum(), 1e-20)
    routed = lat_down @ x
    acc = np.zeros(lat)
    for e in sel:
        w1 = ds.mxfp4(m + f"block_sparse_moe.experts.{e}.w1.weight")
        w3 = ds.mxfp4(m + f"block_sparse_moe.experts.{e}.w3.weight")
        w2 = ds.mxfp4(m + f"block_sparse_moe.experts.{e}.w2.weight")
        act = situ_gate(w1 @ routed, g["situ_beta"]) * situ_up(w3 @ routed, g["situ_lb"])
        acc += (probs[e] * exp_scale[e] / w_sum) * (w2 @ act)
    acc = rmsnorm(acc, lat_norm, g["eps"])
    out = lat_up @ acc
    act = situ_gate(sh1 @ x, g["situ_beta"]) * situ_up(sh3 @ x, g["situ_lb"])
    return out + sh2 @ act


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
             mm=np.array(m[A + "logit_multimax"], dtype=np.float32),
             vocab=int(m[A + "vocab_size"]), rank=int(m[A + "dspark.markov_rank"]),
             block=int(m[A + "dspark.block_size"]), noise=int(m[A + "dspark.noise_token_id"]))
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
    # the DSpark draft stage (stage 0): attention block over Td tokens, MoE over Tdm tokens
    ds = Dspark(ModelFile(pack_path), pack_path)
    Td, Tdm = 7, 6
    xd = rng.standard_normal((Td, g["H"]))
    dattn = dstage_attn(g, ds, xd)
    xdm = rng.standard_normal((Tdm, g["H"]))
    dmoe = np.stack([dstage_moe(g, ds, 0, xdm[t]) for t in range(Tdm)])
    # the DSpark chain: feature fold + the markov/confidence/multimax tail over one draft block
    Tc = g["block"]
    feats = rng.standard_normal(3 * g["H"])
    gfold = feature_fold(g, ds, feats)
    hidden = rng.standard_normal((Tc, g["H"]))
    baseL = rng.standard_normal((Tc, g["vocab"])) * 4
    anchor = 3
    finalL, conf, drafted = dstage_chain(g, ds, hidden, baseL, anchor)
    # the full draft block end to end: embeddings -> 3 stages -> head -> logits -> chain
    anchor2 = 5
    dhidden, dlogits = dstage_loop(g, ds, pk, anchor2)
    dfinal, dconf, ddrafted = dstage_chain(g, ds, dhidden, dlogits, anchor2)
    # the windowed draft attention: ring latents built through the inject path (fold -> stage kv ->
    # weighted norm -> rope at the position), then block-uniform attention over live entries + the block
    pos0w, rpos = 100, np.array([88, 90, 93, 95, 97, 98, 99], dtype=np.int64)
    inv_d = yarn_inv_freq(g["rot"], g["comp_base"], 1 / g["yarn_factor"], g["yarn_ctx"], g["beta_fast"], g["beta_slow"])
    rfeats = rng.standard_normal((len(rpos), 3 * g["H"]))
    xw = rng.standard_normal((g["block"], g["H"]))
    win_outs, rlats, rposs = [], [], []
    for s_ in range(3):
        m_ = f"model.mtp.{s_}."
        kvw_, kvn_ = ds.fp8(m_ + "self_attn.linear_kv_proj.weight"), ds.bf16(m_ + "self_attn.kv_layernorm.weight")
        lat = np.zeros((g["window"], g["hd"]))
        pos_arr = np.full(g["window"], -1, dtype=np.int64)
        for p_, f_ in zip(rpos, rfeats):
            kv_ = rmsnorm(kvw_ @ feature_fold(g, ds, f_), kvn_, g["eps"])
            rope(kv_[None, :], g["hd"] - g["rot"], int(p_), inv_d)
            lat[int(p_) % g["window"]] = kv_
            pos_arr[int(p_) % g["window"]] = p_
        rlats.append(lat)
        rposs.append(pos_arr)
        win_outs.append(dstage_attn(g, ds, xw, pos0=pos0w, stage=s_, causal=False,
                                    ring_lat=lat, ring_pos=pos_arr))
    # the windowed draft block end to end over those rings (mirrors ref::dstage_loop with rings)
    anchor_w = 2
    whidden, wlogits = dstage_loop(g, ds, pk, anchor_w, pos0=pos0w, ring_lats=rlats, ring_poss=rposs)
    wfinal, wconf, wdrafted = dstage_chain(g, ds, whidden, wlogits, anchor_w)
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
        f.write(struct.pack("<i", Td))
        f.write(xd.astype("<f4").tobytes())
        f.write(dattn.astype("<f4").tobytes())
        f.write(struct.pack("<i", Tdm))
        f.write(xdm.astype("<f4").tobytes())
        f.write(dmoe.astype("<f4").tobytes())
        f.write(struct.pack("<i", Tc))
        f.write(feats.astype("<f4").tobytes())
        f.write(gfold.astype("<f4").tobytes())
        f.write(hidden.astype("<f4").tobytes())
        f.write(baseL.astype("<f4").tobytes())
        f.write(struct.pack("<i", anchor))
        f.write(finalL.astype("<f4").tobytes())
        f.write(conf.astype("<f4").tobytes())
        f.write(drafted.astype("<i4").tobytes())
        f.write(struct.pack("<i", Tc))
        f.write(struct.pack("<i", anchor2))
        f.write(dhidden.astype("<f4").tobytes())
        f.write(dlogits.astype("<f4").tobytes())
        f.write(dfinal.astype("<f4").tobytes())
        f.write(dconf.astype("<f4").tobytes())
        f.write(ddrafted.astype("<i4").tobytes())
        f.write(struct.pack("<q", pos0w))
        f.write(struct.pack("<i", len(rpos)))
        f.write(rpos.astype("<i8").tobytes())
        f.write(rfeats.astype("<f4").tobytes())
        f.write(xw.astype("<f4").tobytes())
        for o_ in win_outs:
            f.write(o_.astype("<f4").tobytes())
        f.write(struct.pack("<i", anchor_w))
        f.write(whidden.astype("<f4").tobytes())
        f.write(wlogits.astype("<f4").tobytes())
        f.write(wfinal.astype("<f4").tobytes())
        f.write(wconf.astype("<f4").tobytes())
        f.write(wdrafted.astype("<i4").tobytes())
    print(f"oracle written: hca {hca.shape}, mla {mla.shape}, idx {idx.shape}, hc {Thc}, moe {moe.shape}, "
          f"multimax {V}, dspark attn {dattn.shape} moe {dmoe.shape} chain {finalL.shape} "
          f"loop {dlogits.shape} windowed {len(win_outs)}x{win_outs[0].shape} "
          f"winloop {wlogits.shape} -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
