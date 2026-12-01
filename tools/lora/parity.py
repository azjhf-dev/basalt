#!/usr/bin/env python3
"""Delta parity harness: basalt --lora vs llama.cpp --lora (docs/lora.md, iteration 3's run).

Two modes:

  tokens (default): greedy decode agreement. Runs both engines on a fixed prompt set, base and
  adapted, temp 0, and compares the adapted models' exact-match prefixes, the base-vs-base drift,
  and whether both adapters move their engine's output.

  logits: per-position log-prob deltas. basalt dumps each prompt position's logits with
  --diag-serial-prompt --diag-logits (a 16-byte "BSLOGIT1" header, then float32 rows); llama.cpp's
  llama-perplexity --kl-divergence-base dumps quantized log-probs (see llama_perplexity_rows).
  The compared signal is the ADAPTER delta per position: (adapted - base) log-probs in basalt vs the
  same difference in llama.cpp, over the positions llama-perplexity scores (the second half of its
  first context window, minus the last token). Base quant drift (NVFP4/FP8 vs Q8_0) cancels in the
  difference, so what is left is how each engine applies the adapter. Hard gate: the adapted models
  must agree on the argmax token at every compared position. Soft stats: max/mean |delta err| and
  the base-vs-base drift for context.

llama.cpp serves the adapter card's recipe: Q8_0 base GGUF + the F16 adapter GGUF. basalt serves its
dense NVFP4/FP8 pack + --lora the same adapter GGUF. Verified flag spellings against the pinned tree
(f89a243d, 2026-11-27): llama-tokenize -m M -p P --ids [--no-bos] --log-disable; llama-perplexity
-m M -f F -c N -b N --chunks 1 --kl-divergence-base FILE [--lora A --lora-scale S]. basalt's
--lora-scale multiplies the adapter's own alpha/r (default 1.0), the same as llama.cpp's.

Requires a GPU box (Ash's 5090). Basalt must be built from this branch; llama.cpp is cloned and
built at --llama-ref. Pure stdlib, no numpy.

Usage:
  parity.py [--mode tokens|logits] --basalt /path/to/basalt --basalt-pack /path/to/qwen3.8-27B.pack \
            --llama-base /path/to/Qwen3.8-27B-Q8_0.gguf --adapter /path/to/super-adapter-lora-F16.gguf \
            [--llama-ref COMMIT] [--tokens 256] [--workdir /tmp/lora-parity]
"""
import argparse
import array
import json
import math
import os
import struct
import subprocess
import sys

LLAMA_REF_DEFAULT = "f89a243d53c741cecc2b3630e491de61f459294c"  # ggml-org/llama.cpp master, 2026-11-27
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
BASALT_LOGITS_MAGIC = b"BSLOGIT1"
LLAMA_LOGITS_MAGIC = b"_logits_"

PROMPTS = [
    # code
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Implement a thread-safe LRU cache in C++ with std::mutex and std::list.",
    "Explain what this does and then rewrite it without recursion:\ndef f(x): return 1 if x < 2 else x * f(x - 1)",
    # prose
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "Write a short product description for a mechanical keyboard aimed at programmers.",
    "Explain the difference between TCP and UDP to a high-school student.",
]


def run(cmd, **kw):
    print("+", " ".join(cmd))
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw)


def build_llama(ref, workdir):
    src = os.path.join(workdir, "llama.cpp")
    if not os.path.isdir(src):
        run(["git", "clone", LLAMA_REPO, src])
    run(["git", "-C", src, "fetch", "origin"])
    run(["git", "-C", src, "checkout", ref])
    b = os.path.join(src, "build")
    bins = os.path.join(b, "bin")
    if not all(os.path.exists(os.path.join(bins, t)) for t in ("llama-cli", "llama-tokenize", "llama-perplexity")):
        run(["cmake", "-B", b, "-DGGML_CUDA=ON"], cwd=src)
        run(["cmake", "--build", b, "--config", "Release", "-j", "--target",
             "llama-cli", "llama-tokenize", "llama-perplexity"], cwd=src)
    return bins


def llama_tokens(cli, model, prompt, n, adapter=None, lora_scale=None):
    cmd = [cli, "-m", model, "-p", prompt, "-n", str(n), "--temp", "0", "-ngl", "99", "-c", "8192"]
    if adapter:
        cmd += ["--lora", adapter]
        if lora_scale is not None:
            cmd += ["--lora-scale", str(lora_scale)]
    out = run(cmd).stdout
    # llama-cli echoes the prompt then the generation; split on the prompt tail
    gen = out[out.rfind(prompt) + len(prompt):] if prompt in out else out
    return gen.strip()


def llama_prompt_ids(tokenizer, model, prompt, bos=False):
    # basalt generate takes token IDs, not text: tokenize with llama.cpp's own tokenizer so both engines read one id list
    cmd = [tokenizer, "-m", model, "-p", prompt, "--ids", "--log-disable"]
    if not bos:
        cmd.append("--no-bos")
    out = run(cmd).stdout
    return [int(x) for x in out.strip().strip("[]").split(",") if x.strip()]


def llama_gen_ids(cli, tokenizer, model, prompt, n, adapter=None, lora_scale=None):
    # llama-cli prints text; re-tokenize it so both engines compare as id lists (a round trip can merge or split a
    # token at the seam, so treat a one-token disagreement at the very end as noise, not drift)
    return llama_prompt_ids(tokenizer, model, llama_tokens(cli, model, prompt, n, adapter, lora_scale))


def basalt_tokens(basalt, pack, ids, n, adapter=None, lora_scale=None):
    # verified against src/program/cli/help.cpp and generate/adapter.cpp (iteration 4): the CLI is
    # `basalt generate --model FILE --tokens "1,2,3" --max-new N [--lora F --lora-scale S]`, greedy by default,
    # and each generated token prints as a line "T <id>" on stdout (other lines are PP/R/timing noise).
    cmd = [basalt, "generate", "--model", pack, "--tokens", ",".join(map(str, ids)), "--max-new", str(n), "--greedy"]
    if adapter:
        cmd += ["--lora", adapter]
        if lora_scale is not None:
            cmd += ["--lora-scale", str(lora_scale)]
    out = run(cmd).stdout
    return [int(l.split()[1]) for l in out.splitlines() if l.startswith("T ")]


def basalt_logits(basalt, pack, ids, dump_path, adapter=None, lora_scale=None):
    # --diag-serial-prompt runs the prompt one decode step at a time so every position's logits land in the dump;
    # --max-new 1 keeps the dump to exactly len(ids) rows (row i = logits after consuming token i, predicting i+1).
    cmd = [basalt, "generate", "--model", pack, "--tokens", ",".join(map(str, ids)), "--max-new", "1", "--greedy",
           "--diag-serial-prompt", "--diag-logits", dump_path]
    if adapter:
        cmd += ["--lora", adapter]
        if lora_scale is not None:
            cmd += ["--lora-scale", str(lora_scale)]
    run(cmd)
    with open(dump_path, "rb") as f:
        data = f.read()
    if data[:8] != BASALT_LOGITS_MAGIC:
        raise SystemExit(f"{dump_path}: bad basalt logits header (branch too old? needs the BSLOGIT1 header commit)")
    n_vocab = struct.unpack_from("<I", data, 8)[0]
    rows = (len(data) - 16) // (4 * n_vocab)
    if (len(data) - 16) % (4 * n_vocab) != 0 or rows != len(ids):
        raise SystemExit(f"{dump_path}: {len(data)} bytes is not 16 + {len(ids)} rows of {n_vocab} float32")
    flat = array.array("f")
    flat.frombytes(data[16:])
    return n_vocab, [memoryview(flat)[i * n_vocab:(i + 1) * n_vocab] for i in range(rows)]


def llama_perplexity_rows(perplexity, model, prompt_path, dump_path, n_ctx, adapter=None, lora_scale=None):
    # llama-perplexity scores only the second half of each context window, and clears the KV between chunks, so
    # run exactly one chunk: --chunks 1 with n_ctx = len(tokens)//2 covers positions n_ctx/2 .. n_ctx-2 of the
    # prompt with full context. The dump is: magic(8) n_ctx(i32) n_vocab(i32) n_chunk(i32) tokens(n_chunk*n_ctx
    # i32), then per chunk (n_ctx-1-n_ctx/2) rows of nv = 2*ceil(n_vocab/2)+4 uint16: [scale:f32, min_log_prob:f32
    # as the first 4 uint16][n_vocab quantized log-probs, logp = scale*q + min_log_prob, clamped at -16 below max].
    cmd = [perplexity, "-m", model, "-f", prompt_path, "-c", str(n_ctx), "-b", str(n_ctx), "--chunks", "1",
           "--kl-divergence-base", dump_path, "-ngl", "99", "--log-disable"]
    if adapter:
        cmd += ["--lora", adapter]
        if lora_scale is not None:
            cmd += ["--lora-scale", str(lora_scale)]
    run(cmd)
    with open(dump_path, "rb") as f:
        data = f.read()
    if data[:8] != LLAMA_LOGITS_MAGIC:
        raise SystemExit(f"{dump_path}: bad llama logits header")
    file_n_ctx, n_vocab, n_chunk = struct.unpack_from("<3i", data, 8)
    if file_n_ctx != n_ctx or n_chunk != 1:
        raise SystemExit(f"{dump_path}: header says n_ctx={file_n_ctx} n_chunk={n_chunk}, expected {n_ctx}/1")
    off = 20 + n_chunk * n_ctx * 4
    toks = list(struct.unpack_from(f"<{n_chunk * n_ctx}i", data, 20))
    nv = 2 * ((n_vocab + 1) // 2) + 4
    n_rows = n_ctx - 1 - n_ctx // 2
    if len(data) != off + n_chunk * n_rows * nv * 2:
        raise SystemExit(f"{dump_path}: {len(data)} bytes, expected {off + n_chunk * n_rows * nv * 2}")
    rows = []
    for r in range(n_rows):
        base = off + r * nv * 2
        scale, min_log_prob = struct.unpack_from("<2f", data, base)
        q = struct.unpack_from(f"<{n_vocab}H", data, base + 8)
        rows.append((scale, min_log_prob, q))
    first = n_ctx // 2
    return toks, n_vocab, [(first + r, row) for r, row in enumerate(rows)]


def log_probs_from_logits(row):
    m = max(row)
    se = sum(math.exp(v - m) for v in row)
    lse = m + math.log(se)
    return [v - lse for v in row]


def logits_mode(a, bins):
    tokenizer = os.path.join(bins, "llama-tokenize")
    perplexity = os.path.join(bins, "llama-perplexity")
    report = []
    ok_all = True
    for i, p in enumerate(PROMPTS):
        ids = llama_prompt_ids(tokenizer, a.llama_base, p, bos=True)  # perplexity adds BOS the same way
        n_ctx = len(ids) // 2
        if n_ctx < 8:
            print(f"prompt {i}: {len(ids)} tokens is too short for the logits mode", file=sys.stderr)
            continue
        pp = os.path.join(a.workdir, f"prompt-{i}.txt")
        with open(pp, "w") as f:
            f.write(p)
        bb = os.path.join(a.workdir, f"p{i}-basalt-base.bin")
        ba = os.path.join(a.workdir, f"p{i}-basalt-lora.bin")
        lb = os.path.join(a.workdir, f"p{i}-llama-base.bin")
        la = os.path.join(a.workdir, f"p{i}-llama-lora.bin")
        nv_b, rows_bb = basalt_logits(a.basalt, a.basalt_pack, ids, bb)
        nv_b2, rows_ba = basalt_logits(a.basalt, a.basalt_pack, ids, ba, a.adapter, a.lora_scale)
        toks_l, nv_l, rows_lb = llama_perplexity_rows(perplexity, a.llama_base, pp, lb, n_ctx)
        toks_l2, nv_l2, rows_la = llama_perplexity_rows(perplexity, a.llama_base, pp, la, n_ctx, a.adapter, a.lora_scale)
        if not (nv_b == nv_b2 == nv_l == nv_l2):
            raise SystemExit(f"prompt {i}: vocab mismatch basalt {nv_b}/{nv_b2} llama {nv_l}/{nv_l2}")
        if toks_l != ids[:n_ctx] or toks_l2 != ids[:n_ctx]:
            raise SystemExit(f"prompt {i}: llama scored a different token list than the shared ids")
        pos_l = {pos for pos, _ in rows_lb}
        if pos_l != {pos for pos, _ in rows_la}:
            raise SystemExit(f"prompt {i}: base and adapted llama dumps cover different positions")
        max_err = mean_err = base_drift = 0.0
        compared = mismatch = 0
        for (pos, (s_b, m_b, q_b)), (_, (s_a, m_a, q_a)) in zip(rows_lb, rows_la):
            lp_bb = log_probs_from_logits(rows_bb[pos])
            lp_ba = log_probs_from_logits(rows_ba[pos])
            # q > 0 = above llama.cpp's clamp floor (max_logit - 16); compare only where both llama rows are exact
            d_err = drift = 0.0
            for v in range(nv_b):
                if q_b[v] == 0 or q_a[v] == 0:
                    continue
                lp_lb = s_b * q_b[v] + m_b
                lp_la = s_a * q_a[v] + m_a
                e = abs((lp_ba[v] - lp_bb[v]) - (lp_la - lp_lb))
                if e > d_err:
                    d_err = e
                d = abs(lp_bb[v] - lp_lb)
                if d > drift:
                    drift = d
            mean_err += d_err
            max_err = max(max_err, d_err)
            base_drift = max(base_drift, drift)
            am_b = lp_ba.index(max(lp_ba))
            am_l = max(range(nv_b), key=lambda v: q_a[v])  # s_a > 0, so argmax of the dequantized row is argmax of q_a
            if am_b != am_l:
                mismatch += 1
            compared += 1
        row = {
            "prompt": i,
            "positions": compared,
            "n_ctx": n_ctx,
            "adapted_argmax_mismatches": mismatch,
            "max_abs_delta_err": round(max_err, 6),
            "mean_abs_delta_err": round(mean_err / compared, 6) if compared else None,
            "base_logprob_drift_max": round(base_drift, 6),
        }
        ok_all = ok_all and mismatch == 0
        report.append(row)
        print(json.dumps(row))
    out = os.path.join(a.workdir, "parity-logits-report.json")
    with open(out, "w") as f:
        json.dump({"llama_ref": a.llama_ref, "lora_scale": a.lora_scale, "rows": report}, f, indent=2)
    print(f"report: {out}")
    print(f"adapted argmax agrees at every compared position on all prompts: {ok_all}")
    return 0 if ok_all else 1


def common_prefix(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return i


def tokens_mode(a, bins):
    cli = os.path.join(bins, "llama-cli")
    tokenizer = os.path.join(bins, "llama-tokenize")
    report = []
    for i, p in enumerate(PROMPTS):
        ids = llama_prompt_ids(tokenizer, a.llama_base, p)
        lb = llama_gen_ids(cli, tokenizer, a.llama_base, p, a.tokens)
        la = llama_gen_ids(cli, tokenizer, a.llama_base, p, a.tokens, a.adapter, a.lora_scale)
        bb = basalt_tokens(a.basalt, a.basalt_pack, ids, a.tokens)
        ba = basalt_tokens(a.basalt, a.basalt_pack, ids, a.tokens, a.adapter, a.lora_scale)
        row = {
            "prompt": i,
            "adapted_common_tokens": common_prefix(la, ba),
            "adapted_len_min_tokens": min(len(la), len(ba)),
            "base_common_tokens": common_prefix(lb, bb),
            "llama_adapter_changed_output": la != lb,
            "basalt_adapter_changed_output": ba != bb,
        }
        report.append(row)
        print(json.dumps(row))
    out = os.path.join(a.workdir, "parity-report.json")
    with open(out, "w") as f:
        json.dump({"llama_ref": a.llama_ref, "tokens": a.tokens, "lora_scale": a.lora_scale, "rows": report}, f, indent=2)
    ok = all(r["adapted_common_tokens"] == r["adapted_len_min_tokens"] for r in report)
    changed = all(r["llama_adapter_changed_output"] and r["basalt_adapter_changed_output"] for r in report)
    print(f"report: {out}")
    print(f"greedy exact-match on all {len(report)} prompts: {ok}; adapter moved both engines on all: {changed}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tokens", "logits"], default="tokens")
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--basalt-pack", required=True)
    ap.add_argument("--llama-base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--llama-ref", default=LLAMA_REF_DEFAULT)
    ap.add_argument("--lora-scale", type=float, default=None)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--workdir", default="/tmp/lora-parity")
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    bins = build_llama(a.llama_ref, a.workdir)
    rc = logits_mode(a, bins) if a.mode == "logits" else tokens_mode(a, bins)
    sys.exit(rc)


if __name__ == "__main__":
    main()
