# Replicating Tenet Inkling 2 Mini Unslop (~103 tok/s) on the 5060 Ti

Target: reproduce the r/LocalLLM result
([thread](https://www.reddit.com/r/LocalLLM/comments/1y8zaxa/tenet_inkling_2_mini_unslop_native_basalt_build/))
on the 5060 Ti of the 5090 + 5060 Ti box, using this branch (pinned to upstream v0.6.0 = commit
`111b050`, the exact build the package was tested on). No fork changes are needed: the pack is a
native `.basalt` v2 file.

## What it is

- [Mattres/Tenet-Inkling2-Unslop-v3-Basalt](https://huggingface.co/Mattres/Tenet-Inkling2-Unslop-v3-Basalt):
  `Tenet-Inkling2-Unslop-v3.basalt`, 18.26 GiB, SHA-256
  `e95e049dd39ba81d182e0e04be2e91b3576cdc4afa45cb62a902ee62bbf251d8` (verify against `SHA256SUMS.txt`).
- A repackaging (no requantization) of
  [mr-andrey-isachenko/Tenet-26B-A3B-Inkling2-Unslop-v3](https://huggingface.co/mr-andrey-isachenko/Tenet-26B-A3B-Inkling2-Unslop-v3),
  a fine-tune of Inkling 2 Mini: 26B total, ~3B active, 128 experts / 8 active, with Tenet's DSpark
  MTP drafter and the vision tower. Apache-2.0.
- The card's numbers are self-reported by the packager (the measurer is the packager), one machine,
  no third-party reproduction yet. That is what this replication is for.

## Reported numbers to beat or match (5060 Ti 16 GB, 32 GB RAM, Windows 11, Basalt 0.6.0)

Settings: `--max-context 131072 --kv fp8 --vision dynamic --spec 16` (DSpark acceptance 64-76%).

| Scenario | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| ~2k prompt, 32k-128k window | 3,160-3,440 | 102.6-103.9 |
| 30k prompt | 4,271 | 93.3 |
| 130k filled | 2,667 | 94.8 |
| 262k filled | 1,960 | 52.5 |
| 330k filled (max 336k) | 1,748 | 41.3 |

VRAM flat ~14.0 GiB; 6.7-11.9 GiB of experts in pinned RAM as the window grows.

## Run it (needs the box)

This box has 128 GB RAM against the tested 32 GB, so the 128k profile is comfortable and 262k is
reachable. Beside the QFN IQ3_S server on the 5090, the launcher's Inkling side takes the Tenet pack
directly:

```
INKLING_PACK=/path/to/Tenet-Inkling2-Unslop-v3.basalt \
INKLING_SPEC=16 INKLING_VISION=dynamic \
scripts/qfn-iq3s-inkling2-dual.sh
```

Standalone (nothing on the 5090):

```
basalt serve Tenet-Inkling2-Unslop-v3.basalt \
  --gpu 1 --host 127.0.0.1 --port 8081 \
  --max-context 131072 --kv fp8 --vision dynamic --spec 16
```

Then measure with the same shape as the card: short ~2k chat prompts, a 30k prompt, and filled-context
runs at 130k/262k; record prefill and decode per run and compare against the table above. Differences
to expect: the tested rig was Windows 11 + 9600X + DDR5-6000; this box's CPU, RAM speed and OS will
move the RAM-spill share of decode.

## Notes

- `--kv-resident` is not supported on this model in Basalt 0.6.0 (model card).
- Only Basalt reads the `.basalt` file; there is no GGUF route for this fine-tune's packaging.
- With under 32 GB free RAM, drop `--max-context` to 65536 or 8192 (card's advice).
