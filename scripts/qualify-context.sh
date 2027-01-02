#!/usr/bin/env bash
set -euo pipefail

# Zero-Python RDNA 4 (gfx1201) context & stability qualification suite for
# OpenAI-compatible /v1/chat/completions servers (Radiance / TabbyAPI / vLLM).
# Uses only bash, curl, jq, awk, date, and optional amd-smi / dmesg.
#
# Usage:
#   ./scripts/qualify-context.sh [base_url] [model_name]
#
# Env overrides:
#   BASE_URL              Server base URL (default: http://127.0.0.1:8096/v1)
#   MODEL                 Model ID (default: glimmer-1.5-30b)
#   REASONING_EFFORT      reasoning_effort field (default: low)
#   CURL_TIMEOUT          Per-request curl max-time in seconds (default: 180)
#   LONG_CTX_TIMEOUT      Long-context (16K/64K) curl max-time in seconds (default: 600)
#   SEED                  Seed for Gate 1 greedy determinism (default: 42)
#   DET_MAX_TOKENS        Max tokens for Gate 1 determinism (default: 128)
#   NEEDLE_CONTEXTS       Space-separated token targets for Gate 3 (default: "16384 65536")
#   CHARS_PER_TOKEN       Estimated filler chars per token for Gate 3 (default: 4)
#   CONCURRENCY           Parallel requests for Gate 4 soak (default: 3)
#   CONCURRENT_MAX_TOKENS Max tokens per Gate 4 request (default: 256)
#   GPU_ID                GPU index passed to amd-smi -g (default: 0)
#   AMD_SMI_INTERVAL_S    amd-smi polling interval during soak in seconds (default: 0.5)
#   MAX_TEMP_C            Optional Gate 4 peak hotspot/junction temp limit in C (default: 105)
#   SKIP_GATES            Optional comma-separated gates to skip (e.g. "2,3")

BASE_URL="${1:-${BASE_URL:-http://127.0.0.1:8096/v1}}"
BASE_URL="${BASE_URL%/}"
MODEL="${2:-${MODEL:-glimmer-1.5-30b}}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
CURL_TIMEOUT="${CURL_TIMEOUT:-180}"
LONG_CTX_TIMEOUT="${LONG_CTX_TIMEOUT:-600}"
SEED="${SEED:-42}"
DET_MAX_TOKENS="${DET_MAX_TOKENS:-128}"
NEEDLE_CONTEXTS="${NEEDLE_CONTEXTS:-16384 65536}"
CHARS_PER_TOKEN="${CHARS_PER_TOKEN:-4}"
CONCURRENCY="${CONCURRENCY:-3}"
CONCURRENT_MAX_TOKENS="${CONCURRENT_MAX_TOKENS:-256}"
GPU_ID="${GPU_ID:-0}"
AMD_SMI_INTERVAL_S="${AMD_SMI_INTERVAL_S:-0.5}"
MAX_TEMP_C="${MAX_TEMP_C:-105}"
SKIP_GATES="${SKIP_GATES:-}"

for cmd in curl jq awk date mktemp tr wc head grep tail diff; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "error: missing required tool: $cmd" >&2; exit 1; }
done

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/glimmer-qualify-context.XXXXXX")"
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

should_skip() {
  local gate="$1"
  [[ ",${SKIP_GATES}," == *",${gate},"* ]]
}

# Gate status tracking
G1_STATUS="PENDING"
G2_STATUS="PENDING"
G3_STATUS="PENDING"
G4_STATUS="PENDING"
G1_DETAIL=""
G2_DETAIL=""
G3_DETAIL=""
G4_DETAIL=""
ANY_FAIL=0

# Helper: extract assistant text (prefers .content, falls back to .reasoning_content)
extract_message_text() {
  local resp_file="$1"
  jq -r '
    if ((.choices[0].message.content // "") | length) > 0 then
      .choices[0].message.content
    else
      (.choices[0].message.reasoning_content // "")
    end
  ' "$resp_file" 2>/dev/null || true
}

# Helper: POST JSON file to /chat/completions using --data-binary @file (avoids ARG_MAX)
post_chat_file() {
  local payload_file="$1"
  local resp_file="$2"
  local err_file="$3"
  local timeout_s="$4"

  curl -fsS --max-time "$timeout_s" \
    -H 'Content-Type: application/json' \
    --data-binary "@${payload_file}" \
    "${BASE_URL}/chat/completions" \
    -o "$resp_file" 2>"$err_file"
}

# Helper: generate a unique nonce using pure bash/date (zero Python)
gen_nonce() {
  local tag="$1"
  local ts rand1 rand2
  ts="$(date -u +%Y%m%dT%H%M%SZ)"
  rand1="$(printf '%04x' "$RANDOM")"
  rand2="$(printf '%04x' "$RANDOM")"
  printf 'NIAH-%s-%s-%s%s' "$tag" "$ts" "$rand1" "$rand2"
}

# Helper: collect one amd-smi sample as TSV:
#   vram_used_mib  vram_total_mib  hotspot_c  mem_c  edge_c  power_w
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
        ((.mem_usage.used_vram // .mem_usage.vram_used // .vram.used // null) | num),
        ((.mem_usage.total_vram // .mem_usage.vram_total // .vram.total // null) | num),
        ((.temperature.hotspot // .temperature.junction // null) | num),
        ((.temperature.mem // .temperature.memory // null) | num),
        ((.temperature.edge // null) | num),
        ((.power.socket_power // .power.current_socket_power // .power.average_socket_power // null) | num)
      ] | @tsv
    ' 2>/dev/null || true)"
    if [[ -n "$parsed" && "$parsed" != $'\t\t\t\t\t' ]]; then
      printf '%s\n' "$parsed"
      return 0
    fi
  fi

  # Fallback: plain-text `amd-smi metric` output across ROCm versions.
  raw="$(amd-smi metric -g "$GPU_ID" 2>/dev/null || amd-smi metric 2>/dev/null || true)"
  if [[ -n "$raw" ]]; then
    printf '%s\n' "$raw" | awk '
      function first_num(s) {
        if (match(s, /[0-9]+(\.[0-9]+)?/)) return substr(s, RSTART, RLENGTH)
        return ""
      }
      {
        u = toupper($0)
        if (vu == "" && u ~ /USED_VRAM|VRAM_USED|USED VRAM/) { v = first_num($0); if (v != "") vu = v }
        if (vt == "" && u ~ /TOTAL_VRAM|VRAM_TOTAL|TOTAL VRAM/) { v = first_num($0); if (v != "") vt = v }
        if (hs == "" && u ~ /HOTSPOT|JUNCTION/) { v = first_num($0); if (v != "") hs = v }
        if (mc == "" && u ~ /MEM_TEMP|MEMORY TEMP|MEM:/) { v = first_num($0); if (v != "") mc = v }
        if (ec == "" && u ~ /EDGE/) { v = first_num($0); if (v != "") ec = v }
        if (pw == "" && u ~ /SOCKET_POWER|SOCKET POWER|PPT/) { v = first_num($0); if (v != "") pw = v }
      }
      END {
        printf "%s\t%s\t%s\t%s\t%s\t%s\n", vu, vt, hs, mc, ec, pw
      }
    '
    return 0
  fi
  return 1
}

# Helper: dump filtered GPU/amdgpu/ring/hang lines from dmesg (or journalctl -k).
# Returns 0 on success, non-zero if kernel log access is denied or unavailable.
read_dmesg_gpu_errors() {
  local out_file="$1"
  local pattern='amdgpu.*(error|fault|hang|timeout|reset|page fault|ring .* timeout|vm_context|failed to)|drm.*(error|hang|reset|timeout)|gfx.*(hang|fault|timeout)|gpu reset'

  if command -v dmesg >/dev/null 2>&1; then
    local raw_file="$TMP_DIR/dmesg_raw.$$.txt"
    if dmesg >"$raw_file" 2>/dev/null; then
      grep -iE "$pattern" "$raw_file" >"$out_file" || true
      rm -f "$raw_file"
      return 0
    fi
    rm -f "$raw_file"
  fi

  if command -v journalctl >/dev/null 2>&1; then
    local raw_file="$TMP_DIR/jctl_raw.$$.txt"
    if journalctl -k --no-pager -b >"$raw_file" 2>/dev/null; then
      grep -iE "$pattern" "$raw_file" >"$out_file" || true
      rm -f "$raw_file"
      return 0
    fi
    rm -f "$raw_file"
  fi

  return 1
}

echo "==> glimmer-rdna4 context & stability qualification"
echo "    endpoint:         ${BASE_URL}"
echo "    model:            ${MODEL}"
echo "    reasoning_effort: ${REASONING_EFFORT}"
echo "    seed:             ${SEED}"
echo "    needle_contexts:  ${NEEDLE_CONTEXTS}"
echo "    concurrency:      ${CONCURRENCY} x ${CONCURRENT_MAX_TOKENS} tok"
echo ""

# ---------------------------------------------------------------------------
# Gate 1: Greedy determinism check (2 runs, temperature=0, same seed)
# ---------------------------------------------------------------------------
if should_skip "1"; then
  G1_STATUS="SKIP"
  G1_DETAIL="skipped via SKIP_GATES"
  echo "==> [Gate 1/4] Greedy determinism check: SKIP"
else
  echo "==> [Gate 1/4] Greedy determinism check (2 runs, temperature=0, seed=${SEED})"
  G1_PROMPT="List the first 12 prime numbers separated by single commas with no extra commentary."
  G1_PAYLOAD="$TMP_DIR/g1_payload.json"
  G1_RESP1="$TMP_DIR/g1_resp1.json"
  G1_RESP2="$TMP_DIR/g1_resp2.json"
  G1_ERR1="$TMP_DIR/g1_err1.txt"
  G1_ERR2="$TMP_DIR/g1_err2.txt"
  G1_TXT1="$TMP_DIR/g1_txt1.txt"
  G1_TXT2="$TMP_DIR/g1_txt2.txt"

  jq -cn \
    --arg model "$MODEL" \
    --arg prompt "$G1_PROMPT" \
    --argjson max_tokens "$DET_MAX_TOKENS" \
    --argjson seed "$SEED" \
    --arg effort "$REASONING_EFFORT" \
    '{
      model: $model,
      messages: [{role: "user", content: $prompt}],
      temperature: 0.0,
      seed: $seed,
      max_tokens: $max_tokens,
      reasoning_effort: $effort,
      stream: false
    }' > "$G1_PAYLOAD"

  g1_ok=1
  if ! post_chat_file "$G1_PAYLOAD" "$G1_RESP1" "$G1_ERR1" "$CURL_TIMEOUT"; then
    g1_ok=0
    G1_DETAIL="run 1 HTTP error: $(tr '\n' ' ' < "$G1_ERR1" | head -c 160)"
  elif ! jq -e . "$G1_RESP1" >/dev/null 2>&1; then
    g1_ok=0
    G1_DETAIL="run 1 invalid JSON response"
  elif ! post_chat_file "$G1_PAYLOAD" "$G1_RESP2" "$G1_ERR2" "$CURL_TIMEOUT"; then
    g1_ok=0
    G1_DETAIL="run 2 HTTP error: $(tr '\n' ' ' < "$G1_ERR2" | head -c 160)"
  elif ! jq -e . "$G1_RESP2" >/dev/null 2>&1; then
    g1_ok=0
    G1_DETAIL="run 2 invalid JSON response"
  else
    extract_message_text "$G1_RESP1" > "$G1_TXT1"
    extract_message_text "$G1_RESP2" > "$G1_TXT2"
    len1="$(wc -c < "$G1_TXT1" | tr -d ' ')"
    len2="$(wc -c < "$G1_TXT2" | tr -d ' ')"
    if [[ "$len1" -eq 0 || "$len2" -eq 0 ]]; then
      g1_ok=0
      G1_DETAIL="empty output (len1=${len1}, len2=${len2})"
    elif ! cmp -s "$G1_TXT1" "$G1_TXT2"; then
      g1_ok=0
      G1_DETAIL="non-deterministic mismatch (len1=${len1}, len2=${len2})"
      echo "    run 1 vs run 2 diff (first 20 lines):"
      diff -u "$G1_TXT1" "$G1_TXT2" | head -n 20 | sed 's/^/      /' || true
    else
      preview="$(tr '\n\r\t' '   ' < "$G1_TXT1" | head -c 120)"
      G1_DETAIL="exact match (${len1} bytes): ${preview}"
    fi
  fi

  if [[ "$g1_ok" -eq 1 ]]; then
    G1_STATUS="PASS"
    echo "    PASS: ${G1_DETAIL}"
  else
    G1_STATUS="FAIL"
    ANY_FAIL=1
    echo "    FAIL: ${G1_DETAIL}"
  fi
fi

# ---------------------------------------------------------------------------
# Gate 2: Tool-call & structured JSON response check
# ---------------------------------------------------------------------------
if should_skip "2"; then
  G2_STATUS="SKIP"
  G2_DETAIL="skipped via SKIP_GATES"
  echo "==> [Gate 2/4] Tool-call / JSON response check: SKIP"
else
  echo "==> [Gate 2/4] Tool-call / JSON response check"
  G2_TOOL_PAYLOAD="$TMP_DIR/g2_tool_payload.json"
  G2_TOOL_RESP="$TMP_DIR/g2_tool_resp.json"
  G2_TOOL_ERR="$TMP_DIR/g2_tool_err.txt"
  G2_JSON_PAYLOAD="$TMP_DIR/g2_json_payload.json"
  G2_JSON_RESP="$TMP_DIR/g2_json_resp.json"
  G2_JSON_ERR="$TMP_DIR/g2_json_err.txt"

  jq -cn \
    --arg model "$MODEL" \
    --argjson seed "$SEED" \
    --arg effort "$REASONING_EFFORT" \
    '{
      model: $model,
      messages: [
        {role: "user", content: "Call the get_gpu_telemetry tool for gpu_id 0 with include_vram set to true."}
      ],
      tools: [
        {
          type: "function",
          function: {
            name: "get_gpu_telemetry",
            description: "Retrieve VRAM and temperature telemetry for a GPU device.",
            parameters: {
              type: "object",
              properties: {
                gpu_id: {type: "integer", description: "GPU index"},
                include_vram: {type: "boolean", description: "Include VRAM usage"}
              },
              required: ["gpu_id", "include_vram"]
            }
          }
        }
      ],
      tool_choice: "auto",
      temperature: 0.0,
      seed: $seed,
      max_tokens: 160,
      reasoning_effort: $effort,
      stream: false
    }' > "$G2_TOOL_PAYLOAD"

  tool_ok=0
  tool_msg=""
  if ! post_chat_file "$G2_TOOL_PAYLOAD" "$G2_TOOL_RESP" "$G2_TOOL_ERR" "$CURL_TIMEOUT"; then
    tool_msg="tool_call HTTP error: $(tr '\n' ' ' < "$G2_TOOL_ERR" | head -c 140)"
  elif ! jq -e . "$G2_TOOL_RESP" >/dev/null 2>&1; then
    tool_msg="tool_call invalid JSON response"
  else
    tc_count="$(jq -r '(.choices[0].message.tool_calls // []) | length' "$G2_TOOL_RESP")"
    tc_name="$(jq -r '.choices[0].message.tool_calls[0].function.name // ""' "$G2_TOOL_RESP")"
    tc_args="$(jq -r '.choices[0].message.tool_calls[0].function.arguments // ""' "$G2_TOOL_RESP")"
    if [[ "$tc_count" -lt 1 ]]; then
      tool_msg="tool_calls empty"
    elif [[ "$tc_name" != "get_gpu_telemetry" ]]; then
      tool_msg="unexpected tool name: ${tc_name}"
    elif ! printf '%s' "$tc_args" | jq -e 'type == "object" and (.gpu_id == 0) and (.include_vram == true)' >/dev/null 2>&1; then
      tool_msg="invalid tool arguments JSON: $(printf '%s' "$tc_args" | tr '\n' ' ' | head -c 120)"
    else
      tool_ok=1
      tool_msg="tool_calls ok (${tc_name} ${tc_args})"
    fi
  fi
  echo "    [2a] tool_calls: ok=${tool_ok} (${tool_msg})"

  jq -cn \
    --arg model "$MODEL" \
    --argjson seed "$SEED" \
    --arg effort "$REASONING_EFFORT" \
    '{
      model: $model,
      messages: [
        {role: "system", content: "You must respond with a single valid JSON object only. No markdown fences."},
        {role: "user", content: "Return a JSON object with keys \"status\" set to \"ok\", \"arch\" set to \"gfx1201\", and \"vram_gb\" set to 16."}
      ],
      response_format: {type: "json_object"},
      temperature: 0.0,
      seed: $seed,
      max_tokens: 128,
      reasoning_effort: $effort,
      stream: false
    }' > "$G2_JSON_PAYLOAD"

  json_ok=0
  json_msg=""
  if ! post_chat_file "$G2_JSON_PAYLOAD" "$G2_JSON_RESP" "$G2_JSON_ERR" "$CURL_TIMEOUT"; then
    json_msg="json_object HTTP error: $(tr '\n' ' ' < "$G2_JSON_ERR" | head -c 140)"
  elif ! jq -e . "$G2_JSON_RESP" >/dev/null 2>&1; then
    json_msg="json_object invalid HTTP JSON response"
  else
    json_body="$(jq -r '.choices[0].message.content // ""' "$G2_JSON_RESP")"
    if printf '%s' "$json_body" | jq -e 'type == "object" and .status == "ok" and .arch == "gfx1201" and (.vram_gb | tonumber) == 16' >/dev/null 2>&1; then
      json_ok=1
      json_msg="json_object ok ($(printf '%s' "$json_body" | tr '\n' ' ' | head -c 100))"
    else
      json_msg="json_object schema/parse mismatch: $(printf '%s' "$json_body" | tr '\n' ' ' | head -c 120)"
    fi
  fi
  echo "    [2b] json_object: ok=${json_ok} (${json_msg})"

  G2_DETAIL="${tool_msg}; ${json_msg}"
  if [[ "$tool_ok" -eq 1 && "$json_ok" -eq 1 ]]; then
    G2_STATUS="PASS"
    echo "    PASS: both tool_calls and json_object verified"
  else
    G2_STATUS="FAIL"
    ANY_FAIL=1
    echo "    FAIL: ${G2_DETAIL}"
  fi
fi

# ---------------------------------------------------------------------------
# Gate 3: Long-context needle-in-a-haystack retrieval (16K & 64K tokens)
# ---------------------------------------------------------------------------
if should_skip "3"; then
  G3_STATUS="SKIP"
  G3_DETAIL="skipped via SKIP_GATES"
  echo "==> [Gate 3/4] Long-context needle-in-a-haystack: SKIP"
else
  echo "==> [Gate 3/4] Long-context needle-in-a-haystack (targets: ${NEEDLE_CONTEXTS} tok, ~50% depth)"
  g3_all_ok=1
  g3_parts=()

  for target_toks in $NEEDLE_CONTEXTS; do
    label="${target_toks}tok"
    nonce="$(gen_nonce "$label")"
    prompt_file="$TMP_DIR/g3_${label}_prompt.txt"
    payload_file="$TMP_DIR/g3_${label}_payload.json"
    resp_file="$TMP_DIR/g3_${label}_resp.json"
    err_file="$TMP_DIR/g3_${label}_err.txt"

    # Generate ~target_toks tokens of unique indexed log filler in pure awk,
    # inserting the unique nonce needle at ~50% depth.
    awk -v target_toks="$target_toks" -v cpt="$CHARS_PER_TOKEN" -v nonce="$nonce" '
      BEGIN {
        # Reserve ~120 tokens for instruction header/footer + needle line.
        filler_toks = target_toks - 120
        if (filler_toks < 100) filler_toks = 100
        # Each filler line is ~80 chars (~20 tokens at 4 chars/tok).
        line_chars = 80
        lines_needed = int((filler_toks * cpt) / line_chars)
        if (lines_needed < 20) lines_needed = 20
        needle_idx = int(lines_needed / 2)

        print "You are running a strict archival retrieval test. Below is a sequence of indexed telemetry log records."
        print "Find the exact secret verification nonce hidden inside the log records and output ONLY that exact nonce string."
        print ""
        for (i = 1; i <= lines_needed; i++) {
          if (i == needle_idx) {
            printf "RECORD-%06d [PRIORITY-ALPHA] EXACT VERIFICATION NONCE: %s (remember this exact code)\n", i, nonce
          } else {
            printf "RECORD-%06d [node-%02d] status=nominal queue=%d crc=%06x latency_us=%d ok\n",
              i, (i % 16), (i * 7 % 97), ((i * 2654435761) % 16777216), (10 + (i * 13 % 180))
          }
        }
        print ""
        print "Question: What is the exact verification nonce listed after \"EXACT VERIFICATION NONCE:\" in the records above? Output ONLY the nonce string with no extra text."
      }
    ' > "$prompt_file"

    # Build JSON payload using --rawfile so large 64K prompts never hit ARG_MAX.
    jq -cn \
      --arg model "$MODEL" \
      --rawfile prompt "$prompt_file" \
      --argjson seed "$SEED" \
      --arg effort "$REASONING_EFFORT" \
      '{
        model: $model,
        messages: [{role: "user", content: $prompt}],
        temperature: 0.0,
        seed: $seed,
        max_tokens: 96,
        reasoning_effort: $effort,
        stream: false
      }' > "$payload_file"

    prompt_bytes="$(wc -c < "$prompt_file" | tr -d ' ')"
    start_ns="$(date +%s%N)"

    if ! post_chat_file "$payload_file" "$resp_file" "$err_file" "$LONG_CTX_TIMEOUT"; then
      g3_all_ok=0
      msg="${label}:HTTP_ERR($(tr '\n' ' ' < "$err_file" | head -c 100))"
      g3_parts+=("$msg")
      echo "    FAIL [${label}] bytes=${prompt_bytes} nonce=${nonce} err=$(tr '\n' ' ' < "$err_file" | head -c 140)"
      continue
    fi

    end_ns="$(date +%s%N)"
    wall_s="$(awk -v s="$start_ns" -v e="$end_ns" 'BEGIN { w=(e-s)/1e9; if(w<0)w=0; printf "%.2f", w }')"

    if ! jq -e . "$resp_file" >/dev/null 2>&1; then
      g3_all_ok=0
      g3_parts+=("${label}:INVALID_JSON")
      echo "    FAIL [${label}] invalid JSON response (wall=${wall_s}s)"
      continue
    fi

    p_toks="$(jq -r '.usage.prompt_tokens // 0' "$resp_file")"
    c_toks="$(jq -r '.usage.prompt_tokens_details.cached_tokens // 0' "$resp_file")"
    answer="$(extract_message_text "$resp_file")"

    if printf '%s' "$answer" | grep -qF "$nonce"; then
      g3_parts+=("${label}:PASS(ptok=${p_toks},wall=${wall_s}s)")
      echo "    PASS [${label}] nonce=${nonce} prompt_tokens=${p_toks} cached=${c_toks} bytes=${prompt_bytes} wall=${wall_s}s"
    else
      g3_all_ok=0
      preview="$(printf '%s' "$answer" | tr '\n\r\t' '   ' | head -c 120)"
      g3_parts+=("${label}:MISS(ptok=${p_toks},wall=${wall_s}s)")
      echo "    FAIL [${label}] expected=${nonce} got=\"${preview}\" prompt_tokens=${p_toks} wall=${wall_s}s"
    fi
  done

  G3_DETAIL="$(IFS='; '; echo "${g3_parts[*]}")"
  if [[ "$g3_all_ok" -eq 1 ]]; then
    G3_STATUS="PASS"
  else
    G3_STATUS="FAIL"
    ANY_FAIL=1
  fi
fi

# ---------------------------------------------------------------------------
# Gate 4: Concurrent c3 soak (256 tok each) + amd-smi + dmesg zero-new-errors
# ---------------------------------------------------------------------------
if should_skip "4"; then
  G4_STATUS="SKIP"
  G4_DETAIL="skipped via SKIP_GATES"
  echo "==> [Gate 4/4] Concurrent c${CONCURRENCY} soak + telemetry + dmesg: SKIP"
else
  echo "==> [Gate 4/4] Concurrent c${CONCURRENCY} soak (${CONCURRENT_MAX_TOKENS} tok/slot) + amd-smi + dmesg"

  # 4a. Baseline dmesg GPU error snapshot
  DMESG_PRE="$TMP_DIR/dmesg_pre.txt"
  DMESG_POST="$TMP_DIR/dmesg_post.txt"
  DMESG_AVAILABLE=0
  DMESG_PRE_COUNT=0
  DMESG_POST_COUNT=0
  DMESG_NEW_COUNT=0

  if read_dmesg_gpu_errors "$DMESG_PRE"; then
    DMESG_AVAILABLE=1
    DMESG_PRE_COUNT="$(wc -l < "$DMESG_PRE" | tr -d ' ')"
    echo "    [4a] dmesg baseline GPU/amdgpu error lines: ${DMESG_PRE_COUNT}"
  else
    echo "    [4a] dmesg baseline: SKIPPED (permission denied or unavailable)"
  fi

  # 4b. Start amd-smi background poller (if installed)
  SMI_AVAILABLE=0
  if command -v amd-smi >/dev/null 2>&1; then
    if sample_amd_smi_once >> "$SMI_SAMPLES_FILE" 2>/dev/null; then
      SMI_AVAILABLE=1
      (
        while true; do
          sample_amd_smi_once >> "$SMI_SAMPLES_FILE" 2>/dev/null || true
          sleep "$AMD_SMI_INTERVAL_S"
        done
      ) &
      SMI_PID="$!"
      echo "    [4b] amd-smi polling started (gpu=${GPU_ID}, interval=${AMD_SMI_INTERVAL_S}s)"
    else
      echo "    [4b] amd-smi present but returned no metrics; telemetry skipped"
    fi
  else
    echo "    [4b] amd-smi not found; telemetry skipped"
  fi

  # 4c. Launch CONCURRENCY parallel requests
  pids=()
  for slot in $(seq 1 "$CONCURRENCY"); do
    s_nonce="$(gen_nonce "c${slot}")"
    s_payload="$TMP_DIR/g4_s${slot}_payload.json"
    s_resp="$TMP_DIR/g4_s${slot}_resp.json"
    s_err="$TMP_DIR/g4_s${slot}_err.txt"
    s_status="$TMP_DIR/g4_s${slot}_status.txt"

    jq -cn \
      --arg model "$MODEL" \
      --arg prompt "Write a concise technical explanation of RDNA 4 wave32 occupancy, LDS bank conflicts, and memory coalescing. Tag: ${s_nonce}" \
      --argjson max_tokens "$CONCURRENT_MAX_TOKENS" \
      --argjson seed "$((SEED + slot))" \
      --arg effort "$REASONING_EFFORT" \
      '{
        model: $model,
        messages: [{role: "user", content: $prompt}],
        temperature: 0.0,
        seed: $seed,
        max_tokens: $max_tokens,
        reasoning_effort: $effort,
        stream: false
      }' > "$s_payload"

    (
      if post_chat_file "$s_payload" "$s_resp" "$s_err" "$CURL_TIMEOUT"; then
        echo "0" > "$s_status"
      else
        echo "1" > "$s_status"
      fi
    ) &
    pids+=("$!")
  done

  SOAK_START_NS="$(date +%s%N)"
  for pid in "${pids[@]}"; do
    wait "$pid" || true
  done
  SOAK_END_NS="$(date +%s%N)"
  SOAK_WALL_S="$(awk -v s="$SOAK_START_NS" -v e="$SOAK_END_NS" 'BEGIN { w=(e-s)/1e9; if(w<0)w=0; printf "%.2f", w }')"

  # Stop amd-smi poller after soak completes
  if [[ -n "$SMI_PID" ]]; then
    kill "$SMI_PID" 2>/dev/null || true
    wait "$SMI_PID" 2>/dev/null || true
    SMI_PID=""
  fi

  ok_slots=0
  total_toks=0
  for slot in $(seq 1 "$CONCURRENCY"); do
    s_resp="$TMP_DIR/g4_s${slot}_resp.json"
    s_err="$TMP_DIR/g4_s${slot}_err.txt"
    s_status="$TMP_DIR/g4_s${slot}_status.txt"
    rc="$(cat "$s_status" 2>/dev/null || echo 1)"
    if [[ "$rc" -eq 0 ]] && jq -e . "$s_resp" >/dev/null 2>&1; then
      c_toks="$(jq -r '.usage.completion_tokens // 0' "$s_resp")"
      txt_len="$(extract_message_text "$s_resp" | wc -c | tr -d ' ')"
      if [[ "$c_toks" -gt 0 || "$txt_len" -gt 0 ]]; then
        ok_slots=$((ok_slots + 1))
        total_toks=$((total_toks + c_toks))
        echo "    [4c] slot ${slot}/${CONCURRENCY}: OK (completion_tokens=${c_toks}, chars=${txt_len})"
      else
        echo "    [4c] slot ${slot}/${CONCURRENCY}: FAIL (empty response)"
      fi
    else
      err_msg="$(tr '\n' ' ' < "$s_err" 2>/dev/null | head -c 140)"
      echo "    [4c] slot ${slot}/${CONCURRENCY}: FAIL (${err_msg:-invalid JSON})"
    fi
  done

  # 4d. Summarize amd-smi VRAM/temp telemetry
  SMI_SUMMARY="unavailable"
  temp_fail=0
  if [[ "$SMI_AVAILABLE" -eq 1 && -s "$SMI_SAMPLES_FILE" ]]; then
    SMI_SUMMARY="$(awk -F'\t' -v max_temp="$MAX_TEMP_C" '
      NF > 0 {
        n++
        if ($1 != "" && ($1 + 0) > peak_vram) peak_vram = $1 + 0
        if ($2 != "" && ($2 + 0) > tot_vram)  tot_vram  = $2 + 0
        if ($3 != "" && ($3 + 0) > peak_hs)   peak_hs   = $3 + 0
        if ($4 != "" && ($4 + 0) > peak_mem)  peak_mem  = $4 + 0
        if ($5 != "" && ($5 + 0) > peak_edge) peak_edge = $5 + 0
        if ($6 != "" && ($6 + 0) > peak_pwr)  peak_pwr  = $6 + 0
      }
      END {
        vram_pct = (tot_vram > 0) ? (100.0 * peak_vram / tot_vram) : 0
        printf "samples=%d peak_vram=%.0f/%.0fMiB(%.1f%%) peak_hotspot=%.1fC peak_mem=%.1fC peak_edge=%.1fC peak_pwr=%.1fW",
               n, peak_vram, tot_vram, vram_pct, peak_hs, peak_mem, peak_edge, peak_pwr
        if (peak_hs > max_temp) printf " [OVER_TEMP_LIMIT>%.1fC]", max_temp
      }
    ' "$SMI_SAMPLES_FILE")"
    echo "    [4d] amd-smi: ${SMI_SUMMARY}"
    if [[ "$SMI_SUMMARY" == *"OVER_TEMP_LIMIT"* ]]; then
      temp_fail=1
    fi
  fi

  # 4e. Post-soak dmesg delta check
  dmesg_fail=0
  dmesg_note="skipped(permission/unavailable)"
  if [[ "$DMESG_AVAILABLE" -eq 1 ]]; then
    if read_dmesg_gpu_errors "$DMESG_POST"; then
      DMESG_POST_COUNT="$(wc -l < "$DMESG_POST" | tr -d ' ')"
      if [[ "$DMESG_POST_COUNT" -gt "$DMESG_PRE_COUNT" ]]; then
        DMESG_NEW_COUNT=$((DMESG_POST_COUNT - DMESG_PRE_COUNT))
        dmesg_fail=1
        dmesg_note="FAIL(+${DMESG_NEW_COUNT} new GPU/amdgpu errors)"
        echo "    [4e] dmesg: ${dmesg_note}"
        tail -n "$DMESG_NEW_COUNT" "$DMESG_POST" | head -n 20 | sed 's/^/      /' || true
      else
        dmesg_note="ok(0 new errors, baseline=${DMESG_PRE_COUNT})"
        echo "    [4e] dmesg: ${dmesg_note}"
      fi
    else
      dmesg_note="skipped(post-read failed)"
      echo "    [4e] dmesg: ${dmesg_note}"
    fi
  else
    echo "    [4e] dmesg: ${dmesg_note}"
  fi

  G4_DETAIL="slots=${ok_slots}/${CONCURRENCY} toks=${total_toks} wall=${SOAK_WALL_S}s smi=[${SMI_SUMMARY}] dmesg=${dmesg_note}"
  if [[ "$ok_slots" -eq "$CONCURRENCY" && "$dmesg_fail" -eq 0 && "$temp_fail" -eq 0 ]]; then
    G4_STATUS="PASS"
    echo "    PASS: ${G4_DETAIL}"
  else
    G4_STATUS="FAIL"
    ANY_FAIL=1
    echo "    FAIL: ${G4_DETAIL}"
  fi
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "=================================================================="
echo "QUALIFICATION SUMMARY (${MODEL} @ ${BASE_URL})"
echo "=================================================================="
printf "  Gate 1 (Greedy determinism):     %-4s  %s\n" "$G1_STATUS" "$G1_DETAIL"
printf "  Gate 2 (Tool-call / JSON):       %-4s  %s\n" "$G2_STATUS" "$G2_DETAIL"
printf "  Gate 3 (Long-ctx NIAH 16K/64K):  %-4s  %s\n" "$G3_STATUS" "$G3_DETAIL"
printf "  Gate 4 (c%d soak + SMI + dmesg):  %-4s  %s\n" "$CONCURRENCY" "$G4_STATUS" "$G4_DETAIL"
echo "=================================================================="

if [[ "$ANY_FAIL" -ne 0 ]]; then
  echo "RESULT: FAIL" >&2
  exit 1
fi
echo "RESULT: PASS"
exit 0
