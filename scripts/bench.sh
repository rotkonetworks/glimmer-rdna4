#!/usr/bin/env bash
set -euo pipefail

# Zero-Python streaming benchmark for /v1/chat/completions (TTFT + decode tok/s).
# Usage: ./scripts/bench.sh [base_url] [model_name] [max_tokens]

BASE_URL="${1:-http://127.0.0.1:8096/v1}"
MODEL="${2:-Muse-Glimmer-1.5-30B-EXL3-3.5bpw}"
MAX_TOKENS="${3:-512}"

for cmd in curl jq date; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "missing: $cmd" >&2; exit 1; }
done

PROMPT="Write a concise, zero-dependency Rust function that parses a GGUF v3 header (magic, version, tensor_count, metadata_kv_count) from a byte slice using little-endian reads, with proper bounds checks and unit tests."

PAYLOAD="$(jq -n \
  --arg model "$MODEL" \
  --arg prompt "$PROMPT" \
  --argjson max_tokens "$MAX_TOKENS" \
  '{
    model: $model,
    messages: [{role: "user", content: $prompt}],
    temperature: 0.0,
    max_tokens: $max_tokens,
    reasoning_effort: "low",
    stream: true,
    stream_options: {include_usage: true}
  }')"

echo "==> Benchmarking $MODEL @ $BASE_URL (max_tokens=$MAX_TOKENS, reasoning_effort=low)"
START_NS="$(date +%s%N)"
FIRST_NS=""
CHUNKS=0
COMPLETION_TOKENS=0

while IFS= read -r line; do
  [[ "$line" == data:\ * ]] || continue
  data="${line#data: }"
  [[ "$data" == "[DONE]" ]] && break
  if [[ -z "$FIRST_NS" ]]; then
    FIRST_NS="$(date +%s%N)"
  fi
  usage_tok="$(printf '%s' "$data" | jq -r '.usage.completion_tokens // empty' 2>/dev/null || true)"
  if [[ -n "$usage_tok" ]]; then
    COMPLETION_TOKENS="$usage_tok"
  fi
  delta="$(printf '%s' "$data" | jq -r '.choices[0].delta.content // .choices[0].delta.reasoning_content // empty' 2>/dev/null || true)"
  if [[ -n "$delta" ]]; then
    CHUNKS=$((CHUNKS + 1))
  fi
done < <(curl -fsSN -H 'Content-Type: application/json' -d "$PAYLOAD" "${BASE_URL}/chat/completions")

END_NS="$(date +%s%N)"
TOKENS="$COMPLETION_TOKENS"
if [[ "$TOKENS" -eq 0 ]]; then
  TOKENS="$CHUNKS"
fi

awk -v start="$START_NS" -v first="${FIRST_NS:-$END_NS}" -v end="$END_NS" -v toks="$TOKENS" '
BEGIN {
  ttft = (first - start) / 1e9;
  gen  = (end - first) / 1e9;
  tot  = (end - start) / 1e9;
  tps  = (gen > 0) ? toks / gen : 0;
  printf("TTFT:   %.3f s\n", ttft);
  printf("Tokens: %d\n", toks);
  printf("Decode: %.1f tok/s (wall %.3f s)\n", tps, tot);
}'
