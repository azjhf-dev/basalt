#!/usr/bin/env python3
"""Gold-run anchor (docs/lora.md, parity plan item 3): the HF base + PEFT adapter in BF16, dumping
per-position logits in basalt's BSLOGIT1 format so `parity.py --mode compare` can diff the adapter
deltas against basalt's and llama.cpp's dumps.

For each prompt in parity.py's PROMPTS this writes two files to --workdir:
  p{i}-gold-base.bin / p{i}-gold-lora.bin: 16-byte header (BSLOGIT1, uint32 n_vocab, uint32 0),
  then float32 rows of n_vocab, row i = the model's logits after consuming token i (the same
  convention as `basalt generate --diag-serial-prompt --diag-logits`).

Token ids come from llama-tokenize on the llama.cpp base GGUF (the same ids the other engines see),
so every dump in a compare set covers the same tokens. One forward pass per prompt per variant;
the PEFT model wraps the base in place, so peak memory is one BF16 copy of the 27B (~54 GB) plus
the adapter - Ash's 128 GB box holds it on CPU. --device cuda runs it on the 5090 instead.

Needs: torch, transformers, peft (pip install), and llama-tokenize from a llama.cpp build
(parity.py builds one at the pinned commit; pass its bin dir with --llama-bin).

Usage:
  gold_peft.py --hf-base /path/to/Qwen3.8-27B --peft-adapter /path/to/super-adapter-peft \
               --llama-bin /tmp/lora-parity/llama.cpp/build/bin --llama-base /path/to/Q8_0.gguf \
               [--device cpu|cuda] [--workdir /tmp/lora-gold]
"""
import argparse
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parity import PROMPTS, llama_prompt_ids  # noqa: E402

MAGIC = b"BSLOGIT1"


def dump(path, logits):
    # logits: a [L, V] float32 cpu tensor, row i = after consuming token i (basalt's convention)
    rows, n_vocab = logits.shape
    import numpy as np
    payload = logits.numpy().astype("<f4", copy=False).tobytes()
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", n_vocab, 0))
        f.write(payload)
    print(f"wrote {path}: {rows} rows x {n_vocab}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-base", required=True, help="HF weights dir of the base model")
    ap.add_argument("--peft-adapter", required=True, help="PEFT (safetensors) dir of the adapter")
    ap.add_argument("--llama-bin", required=True, help="dir with llama-tokenize")
    ap.add_argument("--llama-base", required=True, help="llama.cpp base GGUF (tokenization reference)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workdir", default="/tmp/lora-gold")
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel

    tokenizer = os.path.join(a.llama_bin, "llama-tokenize")
    prompts_ids = [llama_prompt_ids(tokenizer, a.llama_base, p, bos=True) for p in PROMPTS]

    torch.set_grad_enabled(False)
    base = AutoModelForCausalLM.from_pretrained(a.hf_base, torch_dtype=torch.bfloat16).to(a.device)
    adapted = PeftModel.from_pretrained(base, a.peft_adapter).to(a.device)

    for i, ids in enumerate(prompts_ids):
        x = torch.tensor([ids], dtype=torch.long, device=a.device)
        for tag, model in (("base", base), ("lora", adapted)):
            logits = model(x).logits[0].float().cpu()  # [L, V] at every prompt position
            if i == 0 and tag == "base":
                print(f"n_vocab={logits.shape[1]}, prompt tokens={logits.shape[0]}")
            dump(os.path.join(a.workdir, f"p{i}-gold-{tag}.bin"), logits)
    print("done. Compare with: parity.py --mode compare --a-base p{i}-gold-base.bin --a-lora p{i}-gold-lora.bin "
          "--b-base <engine base dump> --b-lora <engine lora dump>")


if __name__ == "__main__":
    main()
