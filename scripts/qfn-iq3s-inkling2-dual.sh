#!/usr/bin/env bash
# qfn-iq3s-inkling2-dual.sh — serve Qwen3.8-Flash-Next IQ3_S on an RTX 5090 and
# Inkling 2 Mini on an RTX 5060 Ti 16 GB, as two basalt servers on one box.
# Guide: docs/models/qwen38-flash-next-iq3s-5090.md
#
# Every knob is an env var. Example:
#   QFN_CPUS=0-15 INKLING_CPUS=16-31 scripts/qfn-iq3s-inkling2-dual.sh
set -euo pipefail

BASALT="${BASALT:-basalt}"                 # the built basalt binary
PACK_DIR="${PACK_DIR:-.}"
QFN_PACK="${QFN_PACK:-$PACK_DIR/Qwen3.8-FN-IQ3_S.basalt}"
INKLING_PACK="${INKLING_PACK:-$PACK_DIR/Inkling-2-Mini-NVFP4-MX8.basalt}"

HOST="${HOST:-127.0.0.1}"                  # loopback only; a LAN-bound server is reachable by the whole network
QFN_PORT="${QFN_PORT:-8080}"
INKLING_PORT="${INKLING_PORT:-8081}"

QFN_GPU="${QFN_GPU:-0}"                    # RTX 5090
INKLING_GPU="${INKLING_GPU:-1}"            # RTX 5060 Ti 16 GB

QFN_CONTEXT="${QFN_CONTEXT:-66661}"
QFN_KV="${QFN_KV:-int8}"
INKLING_CONTEXT="${INKLING_CONTEXT:-131072}"
INKLING_KV="${INKLING_KV:-fp8}"
INKLING_SPEC="${INKLING_SPEC:-8}"          # 16 for the Tenet pack (docs/models/tenet-inkling2-5060ti-replication.md)
INKLING_VISION="${INKLING_VISION:-}"       # "dynamic" for the Tenet pack

RAM_RESERVE_MIB="${RAM_RESERVE_MIB:-6144}" # per server, for the OS and the other server

# CPU split: both servers compute their RAM-resident experts on the CPU pool, so pin
# each to its own cores. Default: first half of the online CPUs to QFN, second half to Inkling.
if [ -z "${QFN_CPUS:-}" ] || [ -z "${INKLING_CPUS:-}" ]; then
  NCPU=$(nproc)
  HALF=$((NCPU / 2))
  QFN_CPUS="${QFN_CPUS:-0-$((HALF - 1))}"
  INKLING_CPUS="${INKLING_CPUS:-$HALF-$((NCPU - 1))}"
fi
QFN_POOL_WORKERS="${QFN_POOL_WORKERS:-$(echo "$QFN_CPUS" | awk -F- '{print $2 - $1 + 1}')}"
INKLING_POOL_WORKERS="${INKLING_POOL_WORKERS:-$(echo "$INKLING_CPUS" | awk -F- '{print $2 - $1 + 1}')}"

LOG_DIR="${LOG_DIR:-./basalt-dual-logs}"
mkdir -p "$LOG_DIR"

die() { echo "error: $*" >&2; exit 1; }
command -v "$BASALT" >/dev/null 2>&1 || die "basalt binary not found (BASALT=$BASALT); build first, see docs/building.md"

if [ ! -f "$QFN_PACK" ]; then
  cat >&2 <<EOF
error: $QFN_PACK not found.
Build it from the ISTA-DASLab GGUF (about 84 GB download, ~90 GB free disk needed):
  python3 tools/convert/convert.py \\
    --gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \\
    --sections-from Qwen3.8-FN-NVFP4-DQ6_K.basalt \\
    --out Qwen3.8-FN-IQ3_S.basalt
See docs/models/qwen38-flash-next-iq3s-5090.md.
EOF
  exit 1
fi
[ -f "$INKLING_PACK" ] || die "$INKLING_PACK not found; download Inkling-2-Mini-NVFP4-MX8.basalt from https://huggingface.co/jesdga/Inkling-2-Mini-Basalt"

# RAM preflight: QFN needs roughly (pack size minus what the 5090 holds) in page-locked
# RAM, Inkling about 12 GiB more. Warn early instead of failing deep into the load.
AVAIL_GIB=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)
PACK_GIB=$(du --block-size=1G "$QFN_PACK" | cut -f1)
NEED_GIB=$((PACK_GIB - 28 + 12 + 2 * RAM_RESERVE_MIB / 1024))
echo "== preflight: ${AVAIL_GIB} GiB RAM available, rough need ${NEED_GIB} GiB (pack ${PACK_GIB} GB - ~28 GB on the 5090 + ~12 GiB Inkling + reserves)"
if [ "$AVAIL_GIB" -lt "$NEED_GIB" ]; then
  echo "warning: below the rough need; the QFN server may refuse the load. Lower QFN_CONTEXT first." >&2
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "== cards:"; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
fi

echo "== starting Qwen3.8-Flash-Next IQ3_S on GPU $QFN_GPU, http://$HOST:$QFN_PORT (cpus $QFN_CPUS, ctx $QFN_CONTEXT, kv $QFN_KV)"
taskset -c "$QFN_CPUS" "$BASALT" serve "$QFN_PACK" \
  --gpu "$QFN_GPU" --host "$HOST" --port "$QFN_PORT" \
  --max-context "$QFN_CONTEXT" --kv "$QFN_KV" \
  --pool-workers "$QFN_POOL_WORKERS" --ram-reserve-mib "$RAM_RESERVE_MIB" \
  > "$LOG_DIR/qfn-iq3s.log" 2>&1 &
QFN_PID=$!

echo "== starting Inkling 2 Mini on GPU $INKLING_GPU, http://$HOST:$INKLING_PORT (cpus $INKLING_CPUS, ctx $INKLING_CONTEXT, kv $INKLING_KV, spec $INKLING_SPEC${INKLING_VISION:+, vision $INKLING_VISION})"
taskset -c "$INKLING_CPUS" "$BASALT" serve "$INKLING_PACK" \
  --gpu "$INKLING_GPU" --host "$HOST" --port "$INKLING_PORT" \
  --max-context "$INKLING_CONTEXT" --kv "$INKLING_KV" \
  --spec "$INKLING_SPEC" ${INKLING_VISION:+--vision "$INKLING_VISION"} \
  --pool-workers "$INKLING_POOL_WORKERS" --ram-reserve-mib "$RAM_RESERVE_MIB" \
  > "$LOG_DIR/inkling2.log" 2>&1 &
INKLING_PID=$!

echo "$QFN_PID $INKLING_PID" > "$LOG_DIR/pids"
echo "== pids: QFN $QFN_PID, Inkling $INKLING_PID (logs in $LOG_DIR/, 'kill \$(cat $LOG_DIR/pids)' to stop)"
echo "== loading takes minutes (page-locked RAM fill); watch: tail -f $LOG_DIR/qfn-iq3s.log $LOG_DIR/inkling2.log"
