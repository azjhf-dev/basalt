#!/usr/bin/env python3
"""Delta parity harness: basalt --lora vs llama.cpp --lora (docs/lora.md, iteration 3's run).

Three modes:

  tokens (default): greedy decode agreement. Runs both engines on a fixed prompt set, base and
  adapted, temp 0, and compares the adapted models' exact-match prefixes, the base-vs-base drift,
  and whether both adapters move their engine's output.

  logits: per-position log-prob deltas, live. basalt dumps each prompt position's logits with
  --diag-serial-prompt --diag-logits (a 16-byte "BSLOGIT1" header, then float32 rows); llama.cpp's
  llama-perplexity --kl-divergence-base dumps quantized log-probs. The compared signal is the
  ADAPTER delta per position: (adapted - base) log-probs in one engine vs the same difference in
  the other, over the positions llama-perplexity scores (the second half of its first context
  window, minus the last token). Base quant drift (NVFP4/FP8 vs Q8_0) cancels in the difference,
  so what is left is how each engine applies the adapter.

  compare: the same delta comparison offline, between any two engines' existing dump pairs
  (--a-base/--a-lora vs --b-base/--b-lora). Dumps auto-detect by magic: basalt/gold BSLOGIT1
  float32 logits, llama.cpp _logits_ quantized log-probs. This is how the PEFT gold anchor
  (gold_peft.py) joins: compare basalt-vs-gold and llama-vs-gold from files.

Hard gate in logits/compare: the adapted models must agree on the argmax token at every compared
position. Soft stats: max/mean |delta err| and the base-vs-base drift for context.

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
  parity.py --mode compare --a-base F --a-lora F --b-base F --b-lora F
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


# ---- logit dump loading (both containers, auto-detected by magic) --------------------------------


class Dump:
    """One engine's logit dump as per-position log-probs.

    positions: the token positions covered (row at position i = logits after consuming token i).
    logprobs(pos): the row as a python list of log-probabilities.
    mask(pos): None (every entry exact) or the row's uint16 quantization array, where 0 marks an
    entry at the dump's clamp floor (llama.cpp clamps at max_logit - 16); comparison skips an entry
    either side floored.
    """

    def __init__(self, positions, n_vocab, logprobs_fn, mask_fn=None):
        self.positions = positions
        self.n_vocab = n_vocab
        self._lp = logprobs_fn
        self._mask = mask_fn

    def logprobs(self, pos):
        return self._lp(pos)

    def mask(self, pos):
        return self._mask(pos) if self._mask else None


def _log_probs_from_logits(row):
    m = max(row)
    lse = m + math.log(sum(math.exp(v - m) for v in row))
    return [v - lse for v in row]


def load_dump(path):
    with open(path, "rb") as f:
        data = f.read()
    magic = data[:8]
    if magic == BASALT_LOGITS_MAGIC:
        n_vocab = struct.unpack_from("<I", data, 8)[0]
        if (len(data) - 16) % (4 * n_vocab) != 0:
            raise SystemExit(f"{path}: {len(data)} bytes is not 16 + rows of {n_vocab} float32")
        rows = (len(data) - 16) // (4 * n_vocab)
        flat = array.array("f")
        flat.frombytes(data[16:])
        return Dump(list(range(rows)), n_vocab,
                    lambda pos: _log_probs_from_logits(flat[pos * n_vocab:(pos + 1) * n_vocab]))
    if magic == LLAMA_LOGITS_MAGIC:
        n_ctx, n_vocab, n_chunk = struct.unpack_from("<3i", data, 8)
        nv = 2 * ((n_vocab + 1) // 2) + 4
        n_rows = n_ctx - 1 - n_ctx // 2
        off = 20 + n_chunk * n_ctx * 4
        if len(data) != off + n_chunk * n_rows * nv * 2:
            raise SystemExit(f"{path}: {len(data)} bytes, expected {off + n_chunk * n_rows * nv * 2}")
        # chunk 0's rows cover positions first..n_ctx-2 with full context; later chunks' rows were
        # scored with a cleared KV and are excluded
        first = n_ctx // 2

        def row_at(pos):
            r = pos - first
            base = off + r * nv * 2
            scale, floor = struct.unpack_from("<2f", data, base)
            q = struct.unpack_from(f"<{n_vocab}H", data, base + 8)
            return scale, floor, q

        return Dump([first + r for r in range(n_rows)], n_vocab,
                    lambda pos: [row_at(pos)[0] * v + row_at(pos)[1] for v in row_at(pos)[2]],
                    lambda pos: row_at(pos)[2])
    raise SystemExit(f"{path}: unknown logit dump (magic {magic!r})")


def compare_dumps(a_base, a_lora, b_base, b_lora):
    """The delta comparison between engine A's and engine B's dump pairs, over shared positions."""
    if not (a_base.n_vocab == a_lora.n_vocab == b_base.n_vocab == b_lora.n_vocab):
        raise SystemExit(f"vocab mismatch: {a_base.n_vocab}/{a_lora.n_vocab}/{b_base.n_vocab}/{b_lora.n_vocab}")
    shared = sorted(set(a_base.positions) & set(a_lora.positions) & set(b_base.positions) & set(b_lora.positions))
    if not shared:
        raise SystemExit(f"no shared positions: {a_base.positions[:3]}.. vs {b_base.positions[:3]}..")
    n_vocab = a_base.n_vocab
    max_err = mean_err = base_drift = 0.0
    mismatch = 0
    for pos in shared:
        lp_ab = a_base.logprobs(pos)
        lp_al = a_lora.logprobs(pos)
        lp_bb = b_base.logprobs(pos)
        lp_bl = b_lora.logprobs(pos)
        masks = [m for m in (a_base.mask(pos), a_lora.mask(pos), b_base.mask(pos), b_lora.mask(pos)) if m]
        d_err = drift = 0.0
        for v in range(n_vocab):
            if any(m[v] == 0 for m in masks):
                continue
            e = abs((lp_al[v] - lp_ab[v]) - (lp_bl[v] - lp_bb[v]))
            if e > d_err:
                d_err = e
            # base-vs-base drift, for context: |A_base - B_base| at this entry
            d = abs(lp_ab[v] - lp_bb[v])
            if d > drift:
                drift = d
        mean_err += d_err
        max_err = max(max_err, d_err)
        base_drift = max(base_drift, drift)
        if lp_al.index(max(lp_al)) != lp_bl.index(max(lp_bl)):
            mismatch += 1
    return {
        "positions": len(shared),
        "adapted_argmax_mismatches": mismatch,
        "max_abs_delta_err": round(max_err, 6),
        "mean_abs_delta_err": round(mean_err / len(shared), 6),
        "base_logprob_drift_max": round(base_drift, 6),
    }


# ---- live modes ----------------------------------------------------------------------------------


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
    d = load_dump(dump_path)
    if len(d.positions) != len(ids):
        raise SystemExit(f"{dump_path}: {len(d.positions)} rows, expected one per prompt token ({len(ids)})")
    return d


def llama_logits(perplexity, model, prompt_path, ids, dump_path, adapter=None, lora_scale=None):
    # llama-perplexity scores only the second half of each context window, and clears the KV between chunks, so
    # run exactly one chunk: --chunks 1 with n_ctx = len(tokens)//2 covers positions n_ctx/2 .. n_ctx-2 of the
    # prompt with full context (the flags and dump format verified against tools/perplexity/perplexity.cpp at the
    # pinned commit).
    n_ctx = len(ids) // 2
    cmd = [perplexity, "-m", model, "-f", prompt_path, "-c", str(n_ctx), "-b", str(n_ctx), "--chunks", "1",
           "--kl-divergence-base", dump_path, "-ngl", "99", "--log-disable"]
    if adapter:
        cmd += ["--lora", adapter]
        if lora_scale is not None:
            cmd += ["--lora-scale", str(lora_scale)]
    run(cmd)
    with open(dump_path, "rb") as f:
        data = f.read()
    file_n_ctx, _, n_chunk = struct.unpack_from("<3i", data, 8)
    toks = list(struct.unpack_from(f"<{n_chunk * n_ctx}i", data, 20))
    if file_n_ctx != n_ctx or toks != ids[:n_ctx]:
        raise SystemExit(f"{dump_path}: llama scored a different token list than the shared ids")
    return load_dump(dump_path)


def logits_mode(a, bins):
    tokenizer = os.path.join(bins, "llama-tokenize")
    perplexity = os.path.join(bins, "llama-perplexity")
    report = []
    ok_all = True
    for i, p in enumerate(PROMPTS):
        ids = llama_prompt_ids(tokenizer, a.llama_base, p, bos=True)  # perplexity adds BOS the same way
        if len(ids) // 2 < 8:
            print(f"prompt {i}: {len(ids)} tokens is too short for the logits mode", file=sys.stderr)
            continue
        pp = os.path.join(a.workdir, f"prompt-{i}.txt")
        with open(pp, "w") as f:
            f.write(p)
        d_bb = basalt_logits(a.basalt, a.basalt_pack, ids, os.path.join(a.workdir, f"p{i}-basalt-base.bin"))
        d_ba = basalt_logits(a.basalt, a.basalt_pack, ids, os.path.join(a.workdir, f"p{i}-basalt-lora.bin"),
                             a.adapter, a.lora_scale)
        d_lb = llama_logits(perplexity, a.llama_base, pp, ids, os.path.join(a.workdir, f"p{i}-llama-base.bin"))
        d_la = llama_logits(perplexity, a.llama_base, pp, ids, os.path.join(a.workdir, f"p{i}-llama-lora.bin"),
                            a.adapter, a.lora_scale)
        row = {"prompt": i}
        row.update(compare_dumps(d_bb, d_ba, d_lb, d_la))
        ok_all = ok_all and row["adapted_argmax_mismatches"] == 0
        report.append(row)
        print(json.dumps(row))
    out = os.path.join(a.workdir, "parity-logits-report.json")
    with open(out, "w") as f:
        json.dump({"llama_ref": a.llama_ref, "lora_scale": a.lora_scale, "rows": report}, f, indent=2)
    print(f"report: {out}")
    print(f"adapted argmax agrees at every compared position on all prompts: {ok_all}")
    return 0 if ok_all else 1


def compare_mode(a):
    row = compare_dumps(load_dump(a.a_base), load_dump(a.a_lora), load_dump(a.b_base), load_dump(a.b_lora))
    print(json.dumps(row))
    ok = row["adapted_argmax_mismatches"] == 0
    print(f"adapted argmax agrees at every compared position: {ok}")
    return 0 if ok else 1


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
        # llama-cli tokenizes -p text adding BOS as the vocab asks, so hand basalt the BOS-consistent ids
        ids = llama_prompt_ids(tokenizer, a.llama_base, p, bos=True)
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
    ap.add_argument("--mode", choices=["tokens", "logits", "compare"], default="tokens")
    ap.add_argument("--basalt")
    ap.add_argument("--basalt-pack")
    ap.add_argument("--llama-base")
    ap.add_argument("--adapter")
    ap.add_argument("--a-base")
    ap.add_argument("--a-lora")
    ap.add_argument("--b-base")
    ap.add_argument("--b-lora")
    ap.add_argument("--llama-ref", default=LLAMA_REF_DEFAULT)
    ap.add_argument("--lora-scale", type=float, default=None)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--workdir", default="/tmp/lora-parity")
    a = ap.parse_args()
    if a.mode == "compare":
        for f in (a.a_base, a.a_lora, a.b_base, a.b_lora):
            if not f:
                ap.error("--mode compare needs --a-base --a-lora --b-base --b-lora")
        sys.exit(compare_mode(a))
    for f in (a.basalt, a.basalt_pack, a.llama_base, a.adapter):
        if not f:
            ap.error("live modes need --basalt --basalt-pack --llama-base --adapter")
    os.makedirs(a.workdir, exist_ok=True)
    bins = build_llama(a.llama_ref, a.workdir)
    rc = logits_mode(a, bins) if a.mode == "logits" else tokens_mode(a, bins)
    sys.exit(rc)


if __name__ == "__main__":
    main()
