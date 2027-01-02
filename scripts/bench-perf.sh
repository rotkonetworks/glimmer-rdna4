#!/usr/bin/env bash
set -euo pipefail

# Zero-Python RDNA 4 (gfx1201) performance benchmark harness for Radiance / OpenAI-compatible
# /v1/chat/completions servers. Pure bash + curl + jq + awk + date + optional amd-smi.
#
# Usage:
#   ./scripts/bench-perf.sh [base_url] [model_name]
#
# Env overrides:
#   BASE_URL              Server base URL (default: http://127.0.0.1:8096/v1)
#   MODEL                 Model ID (default: glimmer-1.5-30b)
#   BENCH_NAME            Run label in JSONL ledger (default: perf-<UTC timestamp>)
#   BENCH_LEDGER          JSONL output path (default: /tmp/glimmer-bench.jsonl)
#   DECODE_REPS           Warm decode repetitions (default: 6)
#   DECODE_MAX_TOKENS     Max tokens per warm decode rep (default: 512)
#   WARMUP_REPS           Unmeasured warmup reps before decode (default: 1)
#   PREFILL_CHUNKS        Repeated chunks for cold ~6K-tok prefill (default: 190)
#   CONCURRENCY           Parallel requests for concurrent batch (default: 3)
#   CONCURRENT_MAX_TOKENS Max tokens per concurrent request (default: 256)
#   REASONING_EFFORT      reasoning_effort field (default: low)
#   AMD_SMI_INTERVAL_S    amd-smi polling interval in seconds (default: 0.25)
#   CURL_TIMEOUT          Per-request curl max-time in seconds (default: 180)
#   GPU_ID                GPU index passed to amd-smi -g (default: 0)

BASE_URL="${1:-${BASE_URL:-http://127.0.0.1:8096/v1}}"
BASE_URL="${BASE_URL%/}"
MODEL="${2:-${MODEL:-glimmer-1.5-30b}}"
BENCH_NAME="${BENCH_NAME:-perf-$(date -u +%Y%m%dT%H%M%SZ)}"
BENCH_LEDGER="${BENCH_LEDGER:-/tmp/glimmer-bench.jsonl}"
DECODE_REPS="${DECODE_REPS:-6}"
DECODE_MAX_TOKENS="${DECODE_MAX_TOKENS:-512}"
WARMUP_REPS="${WARMUP_REPS:-1}"
PREFILL_CHUNKS="${PREFILL_CHUNKS:-190}"
CONCURRENCY="${CONCURRENCY:-3}"
CONCURRENT_MAX_TOKENS="${CONCURRENT_MAX_TOKENS:-256}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
AMD_SMI_INTERVAL_S="${AMD_SMI_INTERVAL_S:-0.25}"
CURL_TIMEOUT="${CURL_TIMEOUT:-180}"
GPU_ID="${GPU_ID:-0}"

for cmd in curl jq awk date sort mktemp tr wc head; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "missing required tool: $cmd" >&2; exit 1; }
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
GIT_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")"
GIT_DIRTY=false
if git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  if [[ -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true)" ]]; then
    GIT_DIRTY=true
  fi
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/glimmer-bench-perf.XXXXXX")"
SMI_PID=""
SMI_SAMPLES_FILE="$TMP_DIR/amd_smi.tsv"
: > "$SMI_SAMPLES_FILE"

cleanup() {
  if [[ -n "$SMI_PID" ]]; then
    kill "$SMI_PID" 2>/dev/null || true
    wait "$SMI_PID" 2>/dev/null || true
    SMI_PID=""
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

# Build a streaming /v1/chat/completions request payload.
make_chat_payload() {
  local prompt="$1"
  local max_tokens="$2"
  local stream_flag="$3"
  local temp="${4:-0.0}"
  if [[ "$stream_flag" == "true" ]]; then
    jq -cn \
      --arg model "$MODEL" \
      --arg prompt "$prompt" \
      --argjson max_tokens "$max_tokens" \
      --argjson temp "$temp" \
      --arg effort "$REASONING_EFFORT" \
      '{
        model: $model,
        messages: [{role: "user", content: $prompt}],
        temperature: $temp,
        max_tokens: $max_tokens,
        reasoning_effort: $effort,
        stream: true,
        stream_options: {include_usage: true}
      }'
  else
    jq -cn \
      --arg model "$MODEL" \
      --arg prompt "$prompt" \
      --argjson max_tokens "$max_tokens" \
      --argjson temp "$temp" \
      --arg effort "$REASONING_EFFORT" \
      '{
        model: $model,
        messages: [{role: "user", content: $prompt}],
        temperature: $temp,
        max_tokens: $max_tokens,
        reasoning_effort: $effort,
        stream: false
      }'
  fi
}

# Run a single streaming request and write metrics as JSON to stdout.
# Arguments: payload_file
run_stream_request() {
  local payload_file="$1"
  local err_file
  err_file="$(mktemp "$TMP_DIR/curl_err.XXXXXX")"

  local start_ns first_ns="" end_ns chunks=0 completion_tokens=0 prompt_tokens=0 cached_tokens=0
  local http_ok=1
  start_ns="$(date +%s%N)"

  while IFS= read -r line; do
    [[ "$line" == data:\ * ]] || continue
    local data="${line#data: }"
    [[ "$data" == "[DONE]" ]] && break
    if [[ -z "$first_ns" ]]; then
      first_ns="$(date +%s%N)"
    fi
    local parsed
    parsed="$(printf '%s' "$data" | jq -r '[
      (.usage.completion_tokens // ""),
      (.usage.prompt_tokens // ""),
      (.usage.prompt_tokens_details.cached_tokens // ""),
      (if (.choices[0].delta.content // .choices[0].delta.reasoning_content // "") != "" then "1" else "0" end)
    ] | @tsv' 2>/dev/null || true)"
    if [[ -n "$parsed" ]]; then
      local u_comp u_prompt u_cached has_delta
      IFS=$'\t' read -r u_comp u_prompt u_cached has_delta <<< "$parsed"
      [[ -n "$u_comp" ]] && completion_tokens="$u_comp"
      [[ -n "$u_prompt" ]] && prompt_tokens="$u_prompt"
      [[ -n "$u_cached" ]] && cached_tokens="$u_cached"
      [[ "$has_delta" == "1" ]] && chunks=$((chunks + 1))
    fi
  done < <(curl -fsSN --max-time "$CURL_TIMEOUT" \
    -H 'Content-Type: application/json' \
    -d "@$payload_file" \
    "${BASE_URL}/chat/completions" 2>"$err_file") || http_ok=0

  end_ns="$(date +%s%N)"
  if [[ "$http_ok" -eq 0 ]]; then
    local err_msg
    err_msg="$(tr '\n' ' ' < "$err_file" | head -c 240)"
    rm -f "$err_file"
    jq -cn --arg err "$err_msg" \
      '{ok:false, error:$err, ttft_s:0, decode_s:0, wall_s:0, tokens:0, tok_s:0, prompt_tokens:0, cached_tokens:0}'
    return 1
  fi
  rm -f "$err_file"

  local tokens="$completion_tokens"
  if [[ "$tokens" -eq 0 ]]; then
    tokens="$chunks"
  fi
  [[ -n "$first_ns" ]] || first_ns="$end_ns"

  awk -v start="$start_ns" -v first="$first_ns" -v end="$end_ns" \
      -v toks="$tokens" -v ptoks="$prompt_tokens" -v ctoks="$cached_tokens" '
    BEGIN {
      ttft = (first - start) / 1e9;
      gen  = (end - first) / 1e9;
      wall = (end - start) / 1e9;
      if (ttft < 0) ttft = 0;
      if (gen < 0) gen = 0;
      if (wall < 0) wall = 0;
      tps  = (gen > 0) ? toks / gen : 0;
      printf("{\"ok\":true,\"ttft_s\":%.4f,\"decode_s\":%.4f,\"wall_s\":%.4f,\"tokens\":%d,\"tok_s\":%.2f,\"prompt_tokens\":%d,\"cached_tokens\":%d}\n",
             ttft, gen, wall, toks, tps, ptoks, ctoks);
    }'
}

# Compute min, median, max from a newline-delimited list of numbers.
stats_mmm() {
  local sorted
  sorted="$(sort -n)"
  awk '
    NF > 0 { vals[++n] = $1 }
    END {
      if (n == 0) {
        print "0 0 0"
        exit
      }
      min = vals[1]
      max = vals[n]
      if (n % 2 == 1) {
        med = vals[(n + 1) / 2]
      } else {
        med = (vals[n / 2] + vals[n / 2 + 1]) / 2.0
      }
      printf "%.4f %.4f %.4f\n", min, med, max
    }
  ' <<< "$sorted"
}

# Collect one amd-smi sample as TSV:
# gfxclk_mhz  mclk_mhz  power_w  throttle  vram_used_mib  vram_total_mib  hotspot_c  mem_c
sample_amd_smi_once() {
  local raw=""
  raw="$(amd-smi metric -g "$GPU_ID" --json 2>/dev/null || amd-smi metric --json 2>/dev/null || true)"
  if [[ -n "$raw" ]]; then
    local parsed
    parsed="$(printf '%s' "$raw" | jq -r '
      def num:
        if . == null then ""
        elif type == "object" then ((.value // .val // .clk // "") | num)
        elif type == "number" then tostring
        else (tostring | try (capture("(?<n>[0-9]+(\\.[0-9]+)?)").n) catch "")
        end;
      (if type == "array" then .[0]
       elif (.gpu_data? | type) == "array" then .gpu_data[0]
       else . end) // {} |
      [
        ((.clock.gfx_0.clk // .clock.gfx.clk // .clock.gfx_clk // .clock.sclk.clk // null) | num),
        ((.clock.mem_0.clk // .clock.mem.clk // .clock.mclk.clk // null) | num),
        ((.power.socket_power // .power.current_socket_power // .power.average_socket_power // null) | num),
        ((.throttle_status // .power.throttle_status // .asic.throttle_status // "") | tostring | gsub("[\t\n]"; " ")),
        ((.mem_usage.used_vram // .mem_usage.vram_used // .vram.used // null) | num),
        ((.mem_usage.total_vram // .mem_usage.vram_total // .vram.total // null) | num),
        ((.temperature.hotspot // .temperature.junction // .temperature.edge // null) | num),
        ((.temperature.mem // .temperature.memory // null) | num)
      ] | @tsv
    ' 2>/dev/null || true)"
    if [[ -n "$parsed" && "$parsed" != $'\t\t\t\t\t\t\t' ]]; then
      printf '%s\n' "$parsed"
      return 0
    fi
  fi

  # Fallback: text output from `amd-smi metric` (best-effort across ROCm versions).
  raw="$(amd-smi metric -g "$GPU_ID" 2>/dev/null || amd-smi metric 2>/dev/null || true)"
  if [[ -n "$raw" ]]; then
    printf '%s\n' "$raw" | awk '
      function first_num(s,    t) {
        if (match(s, /[0-9]+(\.[0-9]+)?/)) return substr(s, RSTART, RLENGTH)
        return ""
      }
      {
        u = toupper($0)
        if (gfx == "" && u ~ /GFXCLK|GFX_0|SCLK/) { v = first_num($0); if (v != "") gfx = v }
        if (mclk == "" && u ~ /MCLK|MEM_0/) { v = first_num($0); if (v != "") mclk = v }
        if (pwr == "" && u ~ /SOCKET_POWER|SOCKET POWER|PPT/) { v = first_num($0); if (v != "") pwr = v }
        if (thr == "" && u ~ /THROTTLE/) {
          sub(/.*:/, "", $0); gsub(/^[ \t]+|[ \t]+$/, "", $0); gsub(/\t/, " ", $0); thr = $0
        }
        if (vused == "" && u ~ /USED_VRAM|VRAM_USED|USED:/) { v = first_num($0); if (v != "") vused = v }
        if (vtot == "" && u ~ /TOTAL_VRAM|VRAM_TOTAL|TOTAL:/) { v = first_num($0); if (v != "") vtot = v }
        if (thot == "" && u ~ /HOTSPOT|JUNCTION/) { v = first_num($0); if (v != "") thot = v }
        if (tmem == "" && u ~ /MEM.*TEMP|TEMPERATURE.*MEM|^\s*MEM:/) { v = first_num($0); if (v != "") tmem = v }
      }
      END {
        if (gfx != "" || mclk != "" || pwr != "" || vused != "" || thot != "" || tmem != "") {
          printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", gfx, mclk, pwr, thr, vused, vtot, thot, tmem
        }
      }
    '
  fi
}

start_amd_smi_sampler() {
  if ! command -v amd-smi >/dev/null 2>&1; then
    return 0
  fi
  (
    set +e
    while true; do
      sample_amd_smi_once >> "$SMI_SAMPLES_FILE" 2>/dev/null || true
      sleep "$AMD_SMI_INTERVAL_S"
    done
  ) &
  SMI_PID=$!
}

stop_amd_smi_sampler() {
  if [[ -n "$SMI_PID" ]]; then
    kill "$SMI_PID" 2>/dev/null || true
    wait "$SMI_PID" 2>/dev/null || true
    SMI_PID=""
  fi
}

summarize_amd_smi() {
  if ! command -v amd-smi >/dev/null 2>&1; then
    jq -cn '{available:false,reason:"amd-smi not installed",samples:0}'
    return 0
  fi
  local count
  count="$(wc -l < "$SMI_SAMPLES_FILE" | tr -d ' ')"
  if [[ "${count:-0}" -eq 0 ]]; then
    jq -cn '{available:true,reason:"no parsable telemetry samples",samples:0}'
    return 0
  fi

  awk -F'\t' '
    function upd(k, v) {
      if (v == "" || v !~ /^[0-9]+(\.[0-9]+)?$/) return
      x = v + 0
      cnt[k]++; sum[k] += x; last[k] = x
      if (cnt[k] == 1 || x < mn[k]) mn[k] = x
      if (cnt[k] == 1 || x > mx[k]) mx[k] = x
    }
    {
      rows++
      upd("gfx", $1)
      upd("mclk", $2)
      upd("pwr", $3)
      if ($4 != "" && $4 != "null") thr = $4
      upd("vused", $5)
      upd("vtot", $6)
      upd("thot", $7)
      upd("tmem", $8)
    }
    function jnum(k, mode) {
      if (cnt[k] == 0) return "null"
      if (mode == "avg") return sprintf("%.1f", sum[k] / cnt[k])
      if (mode == "max") return sprintf("%.1f", mx[k])
      if (mode == "min") return sprintf("%.1f", mn[k])
      return sprintf("%.1f", last[k])
    }
    END {
      thr_esc = thr
      gsub(/\\/, "\\\\", thr_esc)
      gsub(/"/, "\\\"", thr_esc)
      thr_json = (thr == "") ? "null" : "\"" thr_esc "\""
      printf "{\"available\":true,\"samples\":%d,\"gfxclk_mhz\":{\"min\":%s,\"avg\":%s,\"max\":%s},\"mclk_mhz\":{\"min\":%s,\"avg\":%s,\"max\":%s},\"socket_power_w\":{\"min\":%s,\"avg\":%s,\"max\":%s},\"throttle_status\":%s,\"vram_used_mib\":{\"avg\":%s,\"max\":%s},\"vram_total_mib\":%s,\"hotspot_c\":{\"avg\":%s,\"max\":%s},\"mem_c\":{\"avg\":%s,\"max\":%s}}\n",
        rows,
        jnum("gfx","min"), jnum("gfx","avg"), jnum("gfx","max"),
        jnum("mclk","min"), jnum("mclk","avg"), jnum("mclk","max"),
        jnum("pwr","min"), jnum("pwr","avg"), jnum("pwr","max"),
        thr_json,
        jnum("vused","avg"), jnum("vused","max"),
        jnum("vtot","last"),
        jnum("thot","avg"), jnum("thot","max"),
        jnum("tmem","avg"), jnum("tmem","max")
    }
  ' "$SMI_SAMPLES_FILE"
}

echo "==> glimmer-rdna4 bench-perf.sh"
echo "    Endpoint: $BASE_URL | Model: $MODEL | Run: $BENCH_NAME"
echo "    Commit:   $GIT_COMMIT (dirty=$GIT_DIRTY)"
echo "    Ledger:   $BENCH_LEDGER"

# ---------------------------------------------------------------------------
# 0. Warmup (unmeasured)
# ---------------------------------------------------------------------------
if [[ "$WARMUP_REPS" -gt 0 ]]; then
  echo "==> [0/4] Warmup (${WARMUP_REPS}x 32 tok)"
  WARM_PAYLOAD="$TMP_DIR/warmup.json"
  make_chat_payload "Reply with OK." 32 "true" "0.0" > "$WARM_PAYLOAD"
  for ((i = 1; i <= WARMUP_REPS; i++)); do
    run_stream_request "$WARM_PAYLOAD" >/dev/null || echo "    warn: warmup rep $i failed" >&2
  done
fi

# ---------------------------------------------------------------------------
# 1. Warm decode reps (default: 6x 512 tok) + live amd-smi sampling
# ---------------------------------------------------------------------------
echo "==> [1/4] Warm decode (${DECODE_REPS}x ${DECODE_MAX_TOKENS} tok) + live amd-smi sampling"
DECODE_PROMPT="Write a concise, zero-dependency Rust function that parses a GGUF v3 header (magic, version, tensor_count, metadata_kv_count) from a byte slice using little-endian reads, with proper bounds checks and unit tests."
DECODE_PAYLOAD="$TMP_DIR/decode.json"
make_chat_payload "$DECODE_PROMPT" "$DECODE_MAX_TOKENS" "true" "0.0" > "$DECODE_PAYLOAD"

TPS_LIST=""
TTFT_LIST=""
DECODE_OK_REPS=0

start_amd_smi_sampler
for ((i = 1; i <= DECODE_REPS; i++)); do
  res="$(run_stream_request "$DECODE_PAYLOAD" || true)"
  ok="$(printf '%s' "$res" | jq -r '.ok')"
  if [[ "$ok" == "true" ]]; then
    tps="$(printf '%s' "$res" | jq -r '.tok_s')"
    ttft="$(printf '%s' "$res" | jq -r '.ttft_s')"
    toks="$(printf '%s' "$res" | jq -r '.tokens')"
    wall="$(printf '%s' "$res" | jq -r '.wall_s')"
    TPS_LIST+="${tps}"$'\n'
    TTFT_LIST+="${ttft}"$'\n'
    DECODE_OK_REPS=$((DECODE_OK_REPS + 1))
    printf '    rep %d/%d: %6.2f tok/s | TTFT %.3fs | %d tok | wall %.3fs\n' \
      "$i" "$DECODE_REPS" "$tps" "$ttft" "$toks" "$wall"
  else
    err="$(printf '%s' "$res" | jq -r '.error // "unknown error"')"
    printf '    rep %d/%d: FAILED (%s)\n' "$i" "$DECODE_REPS" "$err" >&2
  fi
done
stop_amd_smi_sampler

if [[ "$DECODE_OK_REPS" -eq 0 ]]; then
  echo "error: all warm decode reps failed" >&2
  exit 1
fi

read -r DECODE_MIN_TPS DECODE_MED_TPS DECODE_MAX_TPS <<< "$(printf '%s' "$TPS_LIST" | stats_mmm)"
read -r DECODE_MIN_TTFT DECODE_MED_TTFT DECODE_MAX_TTFT <<< "$(printf '%s' "$TTFT_LIST" | stats_mmm)"
printf '    => Decode tok/s: median=%.2f min=%.2f max=%.2f\n' "$DECODE_MED_TPS" "$DECODE_MIN_TPS" "$DECODE_MAX_TPS"
printf '    => Warm TTFT s:  median=%.4f min=%.4f max=%.4f\n' "$DECODE_MED_TTFT" "$DECODE_MIN_TTFT" "$DECODE_MAX_TTFT"

AMD_SMI_JSON="$(summarize_amd_smi)"
echo "    => amd-smi: $AMD_SMI_JSON"

# ---------------------------------------------------------------------------
# 2. Cold unique-nonce ~6K-tok prefill
# ---------------------------------------------------------------------------
echo "==> [2/4] Cold unique-nonce ~6K-tok prefill (chunks=$PREFILL_CHUNKS)"
NONCE="$(date +%s%N)-$$-${RANDOM}"
PREFILL_PROMPT_FILE="$TMP_DIR/prefill_prompt.txt"
{
  printf 'Cold prefill nonce: %s. Ignore this telemetry log and reply with the single word READY.\n' "$NONCE"
  for ((c = 1; c <= PREFILL_CHUNKS; c++)); do
    printf 'Record %04d nonce=%s gpu=gfx1201 cu=64 wave=32 mem_bw=640GBps kv=i6r qblock=16 status=ok latency_us=%d.\n' \
      "$c" "$NONCE" "$((100 + (c * 17) % 900))"
  done
  printf 'End of log (nonce=%s). Reply with READY only.\n' "$NONCE"
} > "$PREFILL_PROMPT_FILE"

PREFILL_PAYLOAD="$TMP_DIR/prefill.json"
jq -cn \
  --arg model "$MODEL" \
  --rawfile prompt "$PREFILL_PROMPT_FILE" \
  --arg effort "$REASONING_EFFORT" \
  '{
    model: $model,
    messages: [{role: "user", content: $prompt}],
    temperature: 0.0,
    max_tokens: 16,
    reasoning_effort: $effort,
    stream: true,
    stream_options: {include_usage: true}
  }' > "$PREFILL_PAYLOAD"

PREFILL_RES="$(run_stream_request "$PREFILL_PAYLOAD" || true)"
PREFILL_OK="$(printf '%s' "$PREFILL_RES" | jq -r '.ok')"
PREFILL_PROMPT_TOKS="$(printf '%s' "$PREFILL_RES" | jq -r '.prompt_tokens')"
PREFILL_CACHED_TOKS="$(printf '%s' "$PREFILL_RES" | jq -r '.cached_tokens')"
PREFILL_TTFT_S="$(printf '%s' "$PREFILL_RES" | jq -r '.ttft_s')"
PREFILL_TOK_S="0.00"
if [[ "$PREFILL_OK" == "true" ]]; then
  if [[ "$PREFILL_PROMPT_TOKS" -eq 0 ]]; then
    # Rough char/4 estimate if server omitted usage.prompt_tokens
    bytes="$(wc -c < "$PREFILL_PROMPT_FILE" | tr -d ' ')"
    PREFILL_PROMPT_TOKS=$((bytes / 4))
  fi
  PREFILL_TOK_S="$(awk -v pt="$PREFILL_PROMPT_TOKS" -v ct="$PREFILL_CACHED_TOKS" -v ttft="$PREFILL_TTFT_S" '
    BEGIN {
      eff = pt - ct; if (eff < 0) eff = pt;
      printf "%.2f", (ttft > 0) ? eff / ttft : 0;
    }')"
  printf '    => Prefill: %d tok (cached=%d) | TTFT %.4fs | %.2f tok/s\n' \
    "$PREFILL_PROMPT_TOKS" "$PREFILL_CACHED_TOKS" "$PREFILL_TTFT_S" "$PREFILL_TOK_S"
else
  echo "    => Prefill FAILED: $(printf '%s' "$PREFILL_RES" | jq -r '.error // "unknown"')" >&2
fi

# ---------------------------------------------------------------------------
# 3. Concurrent batch (default: c3 x 256 tok)
# ---------------------------------------------------------------------------
echo "==> [3/4] Concurrent batch (c${CONCURRENCY} x ${CONCURRENT_MAX_TOKENS} tok)"
CONC_PIDS=()
CONC_START_NS="$(date +%s%N)"
for ((s = 1; s <= CONCURRENCY; s++)); do
  slot_payload="$TMP_DIR/conc_${s}.json"
  slot_out="$TMP_DIR/conc_${s}.out"
  slot_prompt="Slot ${s} (run ${NONCE}): Write a short Rust helper function for SIMD-friendly dot product accumulation with comments and one unit test."
  make_chat_payload "$slot_prompt" "$CONCURRENT_MAX_TOKENS" "true" "0.0" > "$slot_payload"
  (
    run_stream_request "$slot_payload" > "$slot_out" || true
  ) &
  CONC_PIDS+=($!)
done
for pid in "${CONC_PIDS[@]}"; do
  wait "$pid" || true
done
CONC_END_NS="$(date +%s%N)"

CONC_TOTAL_TOKS=0
CONC_OK_SLOTS=0
CONC_SLOTS_JSON="[]"
for ((s = 1; s <= CONCURRENCY; s++)); do
  slot_json="$(cat "$TMP_DIR/conc_${s}.out" 2>/dev/null || echo '{"ok":false,"tokens":0,"tok_s":0,"ttft_s":0}')"
  [[ -n "$slot_json" ]] || slot_json='{"ok":false,"tokens":0,"tok_s":0,"ttft_s":0}'
  s_ok="$(printf '%s' "$slot_json" | jq -r '.ok')"
  s_toks="$(printf '%s' "$slot_json" | jq -r '.tokens')"
  s_tps="$(printf '%s' "$slot_json" | jq -r '.tok_s')"
  s_ttft="$(printf '%s' "$slot_json" | jq -r '.ttft_s')"
  if [[ "$s_ok" == "true" ]]; then
    CONC_TOTAL_TOKS=$((CONC_TOTAL_TOKS + s_toks))
    CONC_OK_SLOTS=$((CONC_OK_SLOTS + 1))
  fi
  CONC_SLOTS_JSON="$(printf '%s' "$CONC_SLOTS_JSON" | jq -c --argjson slot "$slot_json" '. + [$slot]')"
  printf '    slot %d/%d: ok=%s | %d tok | %.2f tok/s | TTFT %.3fs\n' \
    "$s" "$CONCURRENCY" "$s_ok" "$s_toks" "$s_tps" "$s_ttft"
done

CONC_WALL_S="$(awk -v s="$CONC_START_NS" -v e="$CONC_END_NS" 'BEGIN { w=(e-s)/1e9; if(w<0)w=0; printf "%.4f", w }')"
CONC_AGG_TPS="$(awk -v t="$CONC_TOTAL_TOKS" -v w="$CONC_WALL_S" 'BEGIN { printf "%.2f", (w>0) ? t/w : 0 }')"
printf '    => Aggregate: %.2f tok/s | total=%d tok | wall=%.4fs | ok_slots=%d/%d\n' \
  "$CONC_AGG_TPS" "$CONC_TOTAL_TOKS" "$CONC_WALL_S" "$CONC_OK_SLOTS" "$CONCURRENCY"

# ---------------------------------------------------------------------------
# 4. Greedy (temperature: 0) coherence check
# ---------------------------------------------------------------------------
echo "==> [4/4] Greedy coherence check (temperature=0)"
COH_PROMPT="In exactly three short bullet points, state what the TCP three-way handshake packets are (SYN, SYN-ACK, ACK) and what each establishes."
COH_PAYLOAD="$TMP_DIR/coherence.json"
COH_RESP="$TMP_DIR/coherence_resp.json"
COH_ERR="$TMP_DIR/coherence_err.txt"
make_chat_payload "$COH_PROMPT" 160 "false" "0.0" > "$COH_PAYLOAD"

COH_OK=false
COH_REASON="unknown"
COH_TOKS=0
COH_CHARS=0
COH_PREVIEW=""

if curl -fsS --max-time "$CURL_TIMEOUT" \
  -H 'Content-Type: application/json' \
  -d "@$COH_PAYLOAD" \
  "${BASE_URL}/chat/completions" > "$COH_RESP" 2>"$COH_ERR"; then
  if jq -e . "$COH_RESP" >/dev/null 2>&1; then
    coh_text="$(jq -r '(.choices[0].message.content // "") | if length > 0 then . else empty end' "$COH_RESP")"
    if [[ -z "$coh_text" ]]; then
      coh_text="$(jq -r '.choices[0].message.reasoning_content // ""' "$COH_RESP")"
    fi
    COH_TOKS="$(jq -r '.usage.completion_tokens // 0' "$COH_RESP")"
    COH_CHARS="${#coh_text}"
    COH_PREVIEW="$(printf '%s' "$coh_text" | tr '\n\r\t' '   ' | head -c 120)"

    if [[ "$COH_CHARS" -lt 20 ]]; then
      COH_REASON="output too short (${COH_CHARS} chars)"
    elif printf '%s' "$coh_text" | grep -q $'\xef\xbf\xbd'; then
      COH_REASON="contains Unicode replacement char (U+FFFD)"
    else
      loop_check="$(printf '%s' "$coh_text" | awk '
        BEGIN { dup_line=0; max_dup_line=0; prev=""; total_w=0; max_w=0; max_4g=0 }
        {
          line=$0; gsub(/^[ \t]+|[ \t]+$/, "", line)
          if (line != "" && line == prev) {
            dup_line++
            if (dup_line > max_dup_line) max_dup_line = dup_line
          } else if (line != "") {
            dup_line = 1
            prev = line
          }
          n = split(tolower($0), a, /[^a-z0-9]+/)
          for (i=1; i<=n; i++) {
            if (a[i] == "") continue
            total_w++
            wc[a[i]]++
            if (wc[a[i]] > max_w) max_w = wc[a[i]]
            w[++m] = a[i]
          }
        }
        END {
          for (i=1; i<=m-3; i++) {
            g = w[i]" "w[i+1]" "w[i+2]" "w[i+3]
            gc[g]++
            if (gc[g] > max_4g) max_4g = gc[g]
          }
          dom_ratio = (total_w > 0) ? max_w / total_w : 0
          if (max_dup_line >= 3) {
            print "repetition_loop: consecutive duplicate line x" max_dup_line
          } else if (max_4g >= 4) {
            print "repetition_loop: repeated 4-gram x" max_4g
          } else if (total_w >= 20 && dom_ratio > 0.35) {
            printf "repetition_loop: single word ratio %.2f\n", dom_ratio
          } else {
            print "ok"
          }
        }')"
      if [[ "$loop_check" == "ok" ]]; then
        COH_OK=true
        COH_REASON="ok"
      else
        COH_REASON="$loop_check"
      fi
    fi
  else
    COH_REASON="invalid JSON response"
  fi
else
  COH_REASON="http_error: $(tr '\n' ' ' < "$COH_ERR" | head -c 160)"
fi
echo "    => Coherence: ok=$COH_OK reason=\"$COH_REASON\" chars=$COH_CHARS tok=$COH_TOKS"
[[ -n "$COH_PREVIEW" ]] && echo "       preview: $COH_PREVIEW"

# ---------------------------------------------------------------------------
# 5. Append compact JSONL record to ledger
# ---------------------------------------------------------------------------
TS_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
TS_NS="$(date +%s%N)"
DECODE_TPS_JSON="$(printf '%s' "$TPS_LIST" | awk 'NF>0{printf "%s%s",(c++?",":""),$1} END{print ""}')"
DECODE_TTFT_JSON="$(printf '%s' "$TTFT_LIST" | awk 'NF>0{printf "%s%s",(c++?",":""),$1} END{print ""}')"

mkdir -p "$(dirname "$BENCH_LEDGER")"
LEDGER_LINE="$(jq -cn \
  --arg ts_utc "$TS_UTC" \
  --arg ts_ns "$TS_NS" \
  --arg name "$BENCH_NAME" \
  --arg endpoint "$BASE_URL" \
  --arg model "$MODEL" \
  --arg git_commit "$GIT_COMMIT" \
  --argjson git_dirty "$GIT_DIRTY" \
  --argjson decode_reps "$DECODE_OK_REPS" \
  --argjson decode_max_tokens "$DECODE_MAX_TOKENS" \
  --argjson decode_samples_tps "[${DECODE_TPS_JSON}]" \
  --argjson decode_samples_ttft "[${DECODE_TTFT_JSON}]" \
  --argjson decode_med_tps "$DECODE_MED_TPS" \
  --argjson decode_min_tps "$DECODE_MIN_TPS" \
  --argjson decode_max_tps "$DECODE_MAX_TPS" \
  --argjson decode_med_ttft "$DECODE_MED_TTFT" \
  --argjson decode_min_ttft "$DECODE_MIN_TTFT" \
  --argjson decode_max_ttft "$DECODE_MAX_TTFT" \
  --arg prefill_nonce "$NONCE" \
  --argjson prefill_ok "$PREFILL_OK" \
  --argjson prefill_prompt_toks "$PREFILL_PROMPT_TOKS" \
  --argjson prefill_cached_toks "$PREFILL_CACHED_TOKS" \
  --argjson prefill_ttft_s "$PREFILL_TTFT_S" \
  --argjson prefill_tok_s "$PREFILL_TOK_S" \
  --argjson conc_n "$CONCURRENCY" \
  --argjson conc_ok_slots "$CONC_OK_SLOTS" \
  --argjson conc_max_tokens "$CONCURRENT_MAX_TOKENS" \
  --argjson conc_total_toks "$CONC_TOTAL_TOKS" \
  --argjson conc_wall_s "$CONC_WALL_S" \
  --argjson conc_agg_tps "$CONC_AGG_TPS" \
  --argjson conc_slots "$CONC_SLOTS_JSON" \
  --argjson coh_ok "$COH_OK" \
  --arg coh_reason "$COH_REASON" \
  --argjson coh_toks "$COH_TOKS" \
  --argjson coh_chars "$COH_CHARS" \
  --argjson amd_smi "$AMD_SMI_JSON" \
  '{
    ts_utc: $ts_utc,
    ts_ns: $ts_ns,
    name: $name,
    endpoint: $endpoint,
    model: $model,
    git_commit: $git_commit,
    git_dirty: $git_dirty,
    decode: {
      reps: $decode_reps,
      max_tokens: $decode_max_tokens,
      samples_tok_s: $decode_samples_tps,
      samples_ttft_s: $decode_samples_ttft,
      median_tok_s: $decode_med_tps,
      min_tok_s: $decode_min_tps,
      max_tok_s: $decode_max_tps,
      median_ttft_s: $decode_med_ttft,
      min_ttft_s: $decode_min_ttft,
      max_ttft_s: $decode_max_ttft
    },
    prefill: {
      ok: $prefill_ok,
      nonce: $prefill_nonce,
      prompt_tokens: $prefill_prompt_toks,
      cached_tokens: $prefill_cached_toks,
      ttft_s: $prefill_ttft_s,
      tok_s: $prefill_tok_s
    },
    concurrent: {
      concurrency: $conc_n,
      ok_slots: $conc_ok_slots,
      max_tokens: $conc_max_tokens,
      total_tokens: $conc_total_toks,
      wall_s: $conc_wall_s,
      aggregate_tok_s: $conc_agg_tps,
      slots: $conc_slots
    },
    coherence: {
      ok: $coh_ok,
      reason: $coh_reason,
      completion_tokens: $coh_toks,
      chars: $coh_chars
    },
    amd_smi: $amd_smi
  }')"

printf '%s\n' "$LEDGER_LINE" >> "$BENCH_LEDGER"
echo "==> Appended JSONL entry to $BENCH_LEDGER"
