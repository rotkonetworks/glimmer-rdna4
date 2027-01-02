#!/usr/bin/env bash
set -euo pipefail

# Zero-Python RX 9070 XT (gfx1201) model switcher & launcher.
# Cleanly stops any active server on port 8096 before starting the selected model.
# Usage: ./scripts/serve-model.sh [normal|abliterated|radiance] [coexist|dedicated]

MODEL="${1:-normal}"
MODE="${2:-coexist}"
PORT="${PORT:-8096}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
CACHE_DIR="${MODELS_DIR:-$HOME/.cache/exl3-rdna4/models}"
RECIPE_DIR="${RECIPE_DIR:-$HOME/.local/share/exl3-rdna4-recipes}"
RADIANCE_BIN="${RADIANCE_BIN:-$HOME/.local/bin/radiance}"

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
  local engine cid pids listener_pids pid i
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
    export RADIANCE_GLIMMER_SELECTOR_GTT=1
    export GLIMMER_RAD_TREE=1
    export GLIMMER_RAD_TREE_NODES=15

    RAD_FILE="${RAD_FILE:-$CACHE_DIR/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance/muse15-iq4r-s-v4-i8head.rad}"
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
      RAD_CTX="${RAD_CTX:-468992}"
      RAD_KV="${RAD_KV:-i6r}"
    fi

    echo "==> Launching radiance (${RAD_FILE}, mode=${MODE}, ctx=${RAD_CTX}, kv=${RAD_KV}, 15-node tree, port=${PORT})"
    exec "$RADIANCE_BIN" serve \
      --model "$RAD_FILE" \
      --host "$BIND_HOST" \
      --port "$PORT" \
      --ctx-size "$RAD_CTX" \
      --kv-type "$RAD_KV"
    ;;
esac
