# Qwen3.8-Flash-Next IQ3_S on a single RTX 5090, Inkling 2 Mini on the 5060 Ti

Two `basalt serve` processes on one box: the 5090 runs Qwen3.8-Flash-Next as an ISTA-DASLab GSQ-RCO IQ3_S
pack, the 5060 Ti 16 GB runs Inkling 2 Mini. Both are upstream-supported as of v0.6.0; this page is the
conversion how-to plus the one-box setup. The launcher is [scripts/qfn-iq3s-inkling2-dual.sh](../../scripts/qfn-iq3s-inkling2-dual.sh).

## 1. Build the IQ3_S pack

There is no official IQ3_S pack on [huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt).
Convert the ISTA-DASLab GGUF yourself:

1. Download the two shards of `IQ3_S/` from
   [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main/IQ3_S)
   (about 84 GB total; put both files in one directory).
2. Download a verified base pack (`Qwen3.8-FN-NVFP4-DQ6_K.basalt`) from the jesdga repo above. The converter
   takes the tokenizer, chat template, vision tower and MTP drafter sections from it, so the converted pack
   keeps drafting and images.
3. Convert (shard 1 names the rest; the run needs ~90 GB of free disk beside the GGUF):

```
python3 tools/convert/convert.py \
  --gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --sections-from Qwen3.8-FN-NVFP4-DQ6_K.basalt \
  --out Qwen3.8-FN-IQ3_S.basalt
```

Self-converted GSQ-RCO IQ3_S packs are a tested path: the engine's IQ3_S kernels were built for this exact
GGUF layout (one layer's routed gate/up rows are IQ4_XS; handled natively), and community rows run
self-converted packs (`docs/community/runs/qwen3.8-flash-next/fc2415629ad0.json`,
`c175e5d59002.json`, `939c0fe58028.json`).

## 2. What to expect

Single card, experts overflowing to RAM (community rows, upstream `docs/community/runs/qwen3.8-flash-next/`):

| Card | VRAM | Decode tok/s | Notes |
|---|---:|---:|---|
| RTX PRO 4000 Blackwell | 24 GB | 187 | 123 GB RAM, kv int8 |
| RTX 5060 Ti | 16 GB | 152 (93 conv / 192 struct) | 62 GB RAM, kv int8, ctx 66,661 |
| RTX PRO 1000 Laptop | 8 GB | 40 | 94 GB RAM |

A 5090 (32 GB) should land above the 24 GB row. Quality and the two-card reference, upstream
`docs/precision/qwen38-flash-next.md` (5090 400 W + 5060 Ti 180 W, int8 KV, lossy flags off):

| Pack | PPL | KLD mean | Same top-1 | Prose tok/s |
|---|---:|---:|---:|---:|
| IQ3_S | 3.382 | 0.1499 | 87.54% | 341.1 |
| NVFP4 | 3.304 | 0.0614 | 91.81% | 281.6 |
| Q8_0 | 3.282 | 0.0197 | 95.39% | 112.4 |

So IQ3_S is the fast-but-lossier choice: about 21% faster prose decode than NVFP4 on the two-card rig, at
roughly 2.4x the KLD. If quality matters more than speed for a job, serve the NVFP4 pack instead; the
launcher works the same (`QFN_PACK=Qwen3.8-FN-NVFP4-DQ6_K.basalt`).

## 3. Run both models at once

```
scripts/qfn-iq3s-inkling2-dual.sh
```

Defaults (every value has an env override, see the script header):

- Server A: Qwen3.8-FN-IQ3_S on GPU 0, `http://127.0.0.1:8080`, `--max-context 66661 --kv int8`
- Server B: Inkling-2-Mini-NVFP4-MX8 on GPU 1, `http://127.0.0.1:8081`, `--max-context 131072 --kv fp8`
  (the pack: [jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt), 19.6 GB;
  on a 16 GB card 0.6.0 spills its least-routed experts to RAM by itself, one slot about 275 tok/s
  conversation per the 0.6.0 release notes)
- Both bind 127.0.0.1. A server bound to the LAN is reachable by everything on the network; only widen
  `HOST` with `api-key` set.
- CPU: both servers compute their RAM-resident experts on the CPU pool, so the script pins each server to
  its own core set (first half / second half by default; `QFN_CPUS` / `INKLING_CPUS` to override, e.g.
  `QFN_CPUS=0-15 INKLING_CPUS=16-31`). On hybrid Intel parts give the P-cores to whichever model you care
  about more.

### RAM budget on the 128 GB box

| Consumer | Page-locked RAM |
|---|---:|
| QFN IQ3_S experts the 5090 cannot hold (~84 GB pack, ~28-30 GB on card) | ~55 GiB |
| Inkling 2 Mini on the 5060 Ti (ctx 128K, kv fp8) | ~12 GiB |
| Per-server `--ram-reserve-mib` (script sets 6 GiB each) + OS | ~15 GiB |

That leaves headroom, but watch the `RAM floor` log lines on the first start; if either server logs a
shortage, lower its `--max-context` before lowering the reserves.

### Notes

- One card per server here: QFN does not get the 5060 Ti as a `peer`, because the 5060 Ti is busy with
  Inkling. The dual-card QFN prefill fix on branch `fix-qwen4exp-mmq-preload` is for the other topology
  (both cards on one model) and is not needed in this one.
- Inkling's drafter is on by default from the pack; QFN's MTP drafter comes from the `--sections-from`
  base pack. `--spec 0` on either server turns drafting off.
- For coding clients that send no reasoning effort to Inkling, set `"reasoning-effort": "low"` client-side
  (about a third fewer thinking tokens, per the r/LocalLLM 0.6.0 thread).
- Inkling alternative for the 5060 Ti: the Tenet fine-tune pack (~103 tok/s decode reported) -
  [tenet-inkling2-5060ti-replication](tenet-inkling2-5060ti-replication.md).
