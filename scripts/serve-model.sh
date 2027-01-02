#!/usr/bin/env bash
set -euo pipefail

# Zero-Python RX 9070 XT (gfx1201) model switcher & launcher.
# Cleanly stops any active server on port 8096 before starting the selected model.
# Usage: ./scripts/serve-model.sh [normal|abliterated|radiance] [coexist|dedicated]

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL="${1:-normal}"
MODE="${2:-coexist}"
PORT="${PORT:-8096}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
CACHE_DIR="${MODELS_DIR:-$HOME/.cache/exl3-rdna4/models}"
RADIANCE_CACHE_DIR="${RADIANCE_MODELS_DIR:-$HOME/.cache/radiance/models}"
RECIPE_DIR="${RECIPE_DIR:-$HOME/.local/share/exl3-rdna4-recipes}"
RADIANCE_BIN="${RADIANCE_BIN:-$HOME/.local/bin/radiance-turbo}"
RADIANCE_HOME="${RADIANCE_HOME:-$HOME/rotko/radiance-2.13.0-build/radiance_home}"

usage() {
  echo "Usage: $0 [normal|abliterated|radiance] [coexist|dedicated]" >&2
  exit 2
}

case "$MODEL" in
  normal|abliterated|radiance) ;;
  *) usage ;;
esac

case "$MODE" in
  coexist|dedicated) ;;
  *) usage ;;
esac

stop_active_server() {
  local engine cid listener_pids pid i
  echo "==> Stopping any active server on port ${PORT}..."

  # 1. Stop podman/docker containers publishing PORT
  for engine in podman docker; do
    if command -v "$engine" >/dev/null 2>&1; then
      while IFS= read -r cid; do
        [[ -z "$cid" ]] && continue
        echo "  [stop] ${engine} container ${cid}"
        "$engine" stop -t 10 "$cid" >/dev/null 2>&1 || true
      done < <("$engine" ps --filter "publish=${PORT}" --format '{{.ID}}' 2>/dev/null || true)
    fi
  done

  # 2. Gracefully terminate listener PIDs on PORT via ss / lsof / fuser
  listener_pids=""
  if command -v ss >/dev/null 2>&1; then
    listener_pids="$(ss -ltnp "sport = :${PORT}" 2>/dev/null | sed -n 's/.*pid=\([0-9]\+\).*/\1/p' | sort -u || true)"
  elif command -v lsof >/dev/null 2>&1; then
    listener_pids="$(lsof -tiTCP:"${PORT}" -sTCP:LISTEN 2>/dev/null || true)"
  fi

  if [[ -n "$listener_pids" ]]; then
    for pid in $listener_pids; do
      [[ "$pid" == "$$" || "$pid" == "$PPID" ]] && continue
      echo "  [stop] SIGTERM -> listener PID ${pid}"
      kill -TERM "$pid" 2>/dev/null || true
    done
  elif command -v fuser >/dev/null 2>&1; then
    fuser -k -TERM "${PORT}/tcp" >/dev/null 2>&1 || true
  fi

  # 3. Wait up to 15s for port release
  for i in $(seq 1 15); do
    if command -v ss >/dev/null 2>&1; then
      if ! ss -ltn "sport = :${PORT}" 2>/dev/null | grep -q ":${PORT} "; then
        return 0
      fi
    elif command -v lsof >/dev/null 2>&1; then
      if ! lsof -tiTCP:"${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
        return 0
      fi
    else
      sleep 1
      return 0
    fi
    sleep 1
  done

  echo "warning: port ${PORT} still appears busy after 15s" >&2
}

stop_active_server

export PORT BIND_HOST
export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-12.0.1}"

case "$MODEL" in
  normal)
    export EXL3_INT8_SLICE_N=4096
    export EXL3_GEMV_WMMA=1
    export EXL3_DEC_GROUP=1
    export EXL3_DEC_Q4W=1
    export EXL3_DFLASH2_TREE=16
    export EXL3_ROPE_FP64=1

    export MODEL_REPO="${MODEL_REPO:-Honkware/Muse-Glimmer-1.5-30B-EXL3-3.5bpw}"
    export DRAFTER_REPO="${DRAFTER_REPO:-aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed}"
    export MODEL_DIR="${MODEL_DIR:-$CACHE_DIR/$(basename "$MODEL_REPO")}"
    export DRAFTER_DIR="${DRAFTER_DIR:-$CACHE_DIR/$(basename "$DRAFTER_REPO")}"
    export DRAFT=dflash2
    export VISION=1

    if [[ "$MODE" == "dedicated" ]]; then
      export CTX="${CTX:-256k}"
      export BATCH="${BATCH:-2}"
    else
      export CTX="${CTX:-128k}"
      export BATCH="${BATCH:-1}"
    fi

    echo "==> Launching normal (${MODEL_REPO}, mode=${MODE}, ctx=${CTX}, port=${PORT})"
    if [[ -x "$RECIPE_DIR/container/run.sh" ]]; then
      exec "$RECIPE_DIR/container/run.sh"
    else
      echo "error: exl3-rdna4-recipes launcher not found at $RECIPE_DIR/container/run.sh" >&2
      echo "Run: git clone --depth 1 https://github.com/parth-thakre/exl3-rdna4-recipes $RECIPE_DIR" >&2
      exit 1
    fi
    ;;

  abliterated)
    export EXL3_INT8_SLICE_N=4096
    export EXL3_GEMV_WMMA=1
    export EXL3_DEC_GROUP=1
    export EXL3_DEC_Q4W=1
    export EXL3_DFLASH2_TREE=16
    export EXL3_ROPE_FP64=1

    export MODEL_REPO="mrv777/Muse-Glimmer-1.5-30B-Abliterated-EXL3-SC-3.50bpw-KV8"
    export DRAFTER_REPO="aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed"
    export MODEL_DIR="${MODEL_DIR:-$CACHE_DIR/$(basename "$MODEL_REPO")}"
    export DRAFTER_DIR="${DRAFTER_DIR:-$CACHE_DIR/$(basename "$DRAFTER_REPO")}"
    export DRAFT=dflash2
    export VISION=0
    export KV_CACHE_MODE=kv8

    if [[ "$MODE" == "dedicated" ]]; then
      export CTX="${CTX:-256k}"
      export BATCH="${BATCH:-1}"
    else
      export CTX="${CTX:-128k}"
      export BATCH="${BATCH:-1}"
    fi

    echo "==> Launching abliterated (${MODEL_REPO}, vision=false, mode=${MODE}, ctx=${CTX}, port=${PORT})"
    if [[ -x "$RECIPE_DIR/container/run.sh" ]]; then
      exec "$RECIPE_DIR/container/run.sh"
    else
      echo "error: exl3-rdna4-recipes launcher not found at $RECIPE_DIR/container/run.sh" >&2
      echo "Run: git clone --depth 1 https://github.com/parth-thakre/exl3-rdna4-recipes $RECIPE_DIR" >&2
      exit 1
    fi
    ;;

  radiance)
    unset HSA_OVERRIDE_GFX_VERSION
    export RADIANCE_HOME
    export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"
    export RADIANCE_GLIMMER_SELECTOR_GTT=1
    export GLIMMER_RAD_TREE=1
    export GLIMMER_RAD_CHAIN=1
    export RADIANCE_GLIMMER_FUSE_GHQ=1
    export RADIANCE_I4R_PREFILL_FP8=1
    export RADIANCE_IQR_PREFILL_MALL=0
    export RADIANCE_GLIMMER_QUEST_TOPK=0

    RAD_REL="Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance/muse15-iq4r-s-v4-i8head.rad"
    if [[ -z "${RAD_FILE:-}" ]]; then
      if [[ -f "$RADIANCE_CACHE_DIR/$RAD_REL" ]]; then
        RAD_FILE="$RADIANCE_CACHE_DIR/$RAD_REL"
      else
        RAD_FILE="$CACHE_DIR/$RAD_REL"
      fi
    fi
    if [[ ! -f "$RAD_FILE" ]]; then
      echo "error: Radiance model file not found at $RAD_FILE" >&2
      echo "Run: ./scripts/download-models.sh radiance" >&2
      exit 1
    fi
    if [[ ! -x "$RADIANCE_BIN" ]] && ! command -v "$RADIANCE_BIN" >/dev/null 2>&1; then
      echo "error: Radiance binary not found at $RADIANCE_BIN" >&2
      echo "Build it first with: ./scripts/build-radiance-turbo.sh" >&2
      exit 1
    fi

    if [[ "$MODE" == "dedicated" ]]; then
      RAD_CTX="${RAD_CTX:-638976}"
      RAD_KV="${RAD_KV:-int8}"
    else
      RAD_CTX="${RAD_CTX:-524288}"
      RAD_KV="${RAD_KV:-i6r}"
    fi

    BASE_CFG="${RADIANCE_CONFIG:-$REPO_ROOT/configs/glimmer-radiance-wave5.yaml}"
    if [[ "$BIND_HOST" == "127.0.0.1" && "$PORT" == "8096" && "$MODE" == "coexist" && -f "$BASE_CFG" ]]; then
      RAD_CFG="$BASE_CFG"
    else
      RAD_CFG="$(mktemp /tmp/glimmer-radiance-XXXXXX.yaml)"
      trap 'rm -f "$RAD_CFG"' EXIT
      cat > "$RAD_CFG" <<YAML
server:
  host: ${BIND_HOST}
  port: ${PORT}
memory:
  gpu-headroom-mib: 96
models:
  glimmer-1.5-30b:
    model: ${RAD_FILE}
    tp: 1
    kv-cache-dtype: ${RAD_KV}
    max-model-len: ${RAD_CTX}
    max-num-seqs: 3
    num-speculative-tokens: 15
    max-num-batched-tokens: 1024
    embedding-placement: ram
    vision-tower-placement: disk
    mm-max-patches: 4096
    prefix-cache-mib: 4096
    prefix-resume: nearest
    reply-snapshot: on
    reasoning-effort: low
    temp: 1.0
    top-p: 0.95
    top-k: 64
    min-p: 0.0
YAML
    fi

    echo "==> Launching radiance (${RAD_FILE}, mode=${MODE}, ctx=${RAD_CTX}, kv=${RAD_KV}, cfg=${RAD_CFG}, port=${PORT})"
    exec "$RADIANCE_BIN" --config "$RAD_CFG"
    ;;
esac
