#!/usr/bin/env bash
# swift-inkling2-headtohead.sh — A/B two .basalt packs on one card with identical flags and
# prompts, and report tokens-to-answer, tok/s and loop markers per model.
# Usage: scripts/swift-inkling2-headtohead.sh BASE_PACK SWIFT_PACK
# Env: GPU (default 1), PORT (default 8083), HOST (default 127.0.0.1), BASALT (default basalt),
#      EFFORT (default max), MAX_TOKENS (default 8192), CONTEXT (default 131072), KV (default fp8).
# Guide: docs/models/swift-inkling2-headtohead.md
set -euo pipefail

BASE_PACK="${1:?usage: $0 BASE_PACK SWIFT_PACK}"
SWIFT_PACK="${2:?usage: $0 BASE_PACK SWIFT_PACK}"
GPU="${GPU:-1}"; PORT="${PORT:-8083}"; HOST="${HOST:-127.0.0.1}"; BASALT="${BASALT:-basalt}"
EFFORT="${EFFORT:-max}"; MAX_TOKENS="${MAX_TOKENS:-8192}"; CONTEXT="${CONTEXT:-131072}"; KV="${KV:-fp8}"

command -v "$BASALT" >/dev/null 2>&1 || { echo "error: basalt binary not found (BASALT=$BASALT)" >&2; exit 1; }
command -v curl >/dev/null 2>&1 || { echo "error: curl not found" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "error: python3 not found" >&2; exit 1; }
[ -f "$BASE_PACK" ] || { echo "error: $BASE_PACK missing" >&2; exit 1; }
[ -f "$SWIFT_PACK" ] || { echo "error: $SWIFT_PACK missing" >&2; exit 1; }

WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
OUT="headtohead-$(date +%Y%m%d-%H%M%S)-effort-$EFFORT.csv"
echo "model,prompt_id,completion_tokens,wall_s,tok_s,finish_reason,cap_hit,wait_markers,letme_markers" > "$OUT"

# Fixed prompt set: agentic/coding, short enough to finish well under the cap on a healthy model.
cat > "$WORK/prompts.json" <<'JSON'
[
  {"id": "py-parse", "text": "Write a Python function that parses a syslog line into (timestamp, host, service, message) with a regex, handles the optional PID bracket, and returns None on malformed lines. Include three doctests."},
  {"id": "sql-fix", "text": "This query is slow: SELECT * FROM orders o JOIN users u ON o.user_id=u.id WHERE year(o.created_at)=2026 ORDER BY o.created_at DESC; Explain the two biggest problems and rewrite it, assuming Postgres."},
  {"id": "git-rebase", "text": "I ran git rebase main on my feature branch and now there are conflicts in three files. Give the exact command sequence to resolve them and finish the rebase, and how to abort if it goes wrong."},
  {"id": "bash-rename", "text": "Write a bash one-liner that lowercases all .JPG filenames in the current directory to .jpg, refusing to overwrite existing files."},
  {"id": "code-review", "text": "Review this function for bugs: def avg(nums): total=0\nfor n in nums: total+=n\nreturn total/len(nums). List every bug and edge case, then give the fixed version."},
  {"id": "ambiguous", "text": "My script worked yesterday and today it prints nothing. It reads a CSV and prints the total. List the five most likely causes, ordered by probability, with one command or check for each."}
]
JSON

run_model () {
  local label="$1" pack="$2"
  echo "== $label: starting $pack on gpu $GPU port $PORT"
  "$BASALT" serve "$pack" --gpu "$GPU" --host "$HOST" --port "$PORT" \
    --max-context "$CONTEXT" --kv "$KV" --spec 8 --parallel 1 \
    > "$WORK/server-$label.log" 2>&1 &
  local pid=$!
  for i in $(seq 1 360); do
    curl -sf "http://$HOST:$PORT/v1/models" >/dev/null 2>&1 && break
    kill -0 $pid 2>/dev/null || { echo "error: server died; log:" >&2; tail -5 "$WORK/server-$label.log" >&2; exit 1; }
    sleep 5
  done
  curl -sf "http://$HOST:$PORT/v1/models" >/dev/null 2>&1 || { echo "error: server never came up after 30 min" >&2; exit 1; }

  python3 - "$label" "$HOST" "$PORT" "$EFFORT" "$MAX_TOKENS" "$WORK/prompts.json" "$OUT" <<'PY'
import json, re, subprocess, sys, time
label, host, port, effort, max_tokens, prompts_path, out_path = sys.argv[1:8]
prompts = json.load(open(prompts_path))
out = open(out_path, "a")
for p in prompts:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": p["text"]}],
        "temperature": 0,
        "reasoning_effort": effort,
        "max_completion_tokens": int(max_tokens),
        "stream": False,
    }
    t0 = time.time()
    r = subprocess.run(["curl", "-sf", "-X", "POST", f"http://{host}:{port}/v1/chat/completions",
                        "-H", "Content-Type: application/json", "-d", json.dumps(body)],
                       capture_output=True, text=True)
    wall = time.time() - t0
    if r.returncode != 0:
        print(f"  {p['id']}: REQUEST FAILED: {r.stderr[:200]}", file=sys.stderr)
        out.write(f"{label},{p['id']},,,,,1,,\n"); continue
    d = json.loads(r.stdout)
    choice = d["choices"][0]
    text = choice.get("message", {}).get("content") or ""
    rc = choice.get("message", {}).get("reasoning_content") or ""
    full = text + "\n" + rc
    ct = d.get("usage", {}).get("completion_tokens", "")
    finish = choice.get("finish_reason", "")
    cap = 1 if finish == "length" else 0
    waits = len(re.findall(r"\bwait\b", full, re.I))
    letmes = len(re.findall(r"\blet me\b", full, re.I))
    tps = round(ct / wall, 1) if isinstance(ct, (int, float)) and wall > 0 else ""
    out.write(f"{label},{p['id']},{ct},{wall:.1f},{tps},{finish},{cap},{waits},{letmes}\n")
    print(f"  {p['id']}: {ct} tokens in {wall:.1f}s ({tps} tok/s) finish={finish} wait={waits} letme={letmes}")
out.close()
PY
  kill $pid 2>/dev/null; wait $pid 2>/dev/null || true
  sleep 5   # let the card and RAM drain before the next load
}

run_model base "$BASE_PACK"
run_model swift "$SWIFT_PACK"

echo; echo "== summary ($OUT)"
python3 - "$OUT" <<'PY'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for label in ("base", "swift"):
    rs = [r for r in rows if r["model"] == label and r["completion_tokens"].isdigit()]
    if not rs: continue
    toks = [int(r["completion_tokens"]) for r in rs]
    tps = [float(r["tok_s"]) for r in rs if r["tok_s"]]
    caps = sum(int(r["cap_hit"]) for r in rs)
    markers = sum(int(r["wait_markers"] or 0) + int(r["letme_markers"] or 0) for r in rs)
    print(f"{label}: median tokens-to-answer {statistics.median(toks):.0f}, mean {statistics.mean(toks):.0f}, "
          f"mean tok/s {statistics.mean(tps):.1f}, cap hits {caps}/{len(rs)}, loop markers {markers}")
if {r['model'] for r in rows} >= {"base", "swift"}:
    b = [int(r["completion_tokens"]) for r in rows if r["model"]=="base" and r["completion_tokens"].isdigit()]
    s = [int(r["completion_tokens"]) for r in rows if r["model"]=="swift" and r["completion_tokens"].isdigit()]
    if b and s:
        print(f"swift uses {100*(1-statistics.mean(s)/statistics.mean(b)):.0f}% fewer tokens on mean "
              f"(maker claim: 34-59% fewer on their benchmarks)")
PY