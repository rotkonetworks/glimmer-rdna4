#!/usr/bin/env bash
set -euo pipefail

# Wrapper around parth-thakre/exl3-rdna4-recipes container launcher.
# Keeps Python/TabbyAPI isolated in Podman/Docker off the host.
#
# Examples:
#   MODEL=glimmer35 CTX=128k ./scripts/run-fast.sh     # 151.7 tok/s solo / 202.4 2-slot, 593 MiB free
#   MODEL=glimmer35 CTX=full ./scripts/run-fast.sh     # 256k full GPU, 151.0 tok/s solo
#   MODEL=glimmer   CTX=headroom ./scripts/run-fast.sh # 192k, 1,128 MiB free
#   MODEL=glimmer   CTX=full ./scripts/run-fast.sh     # 320k full GPU, 153.9 tok/s solo

export MODEL="${MODEL:-glimmer35}"
export CTX="${CTX:-128k}"
export BATCH="${BATCH:-2}"
export DRAFT="${DRAFT:-dflash2}"
export VISION="${VISION:-1}"

# Scope EXL3_INT8_SLICE_N=2048 strictly to 3.5 bpw (breaks 288k/320k on 3.0 bpw).
if [[ "$MODEL" == "glimmer35" ]]; then
  export EXL3_INT8_SLICE_N="${EXL3_INT8_SLICE_N:-2048}"
else
  unset EXL3_INT8_SLICE_N || true
fi

RECIPE_DIR="${RECIPE_DIR:-$HOME/.local/share/exl3-rdna4-recipes}"
if [[ ! -d "$RECIPE_DIR" ]]; then
  echo "==> Cloning parth-thakre/exl3-rdna4-recipes -> $RECIPE_DIR"
  git clone --depth 1 https://github.com/parth-thakre/exl3-rdna4-recipes "$RECIPE_DIR"
else
  echo "==> Using existing $RECIPE_DIR"
fi

echo "==> Launching MODEL=$MODEL CTX=$CTX BATCH=$BATCH DRAFT=$DRAFT VISION=$VISION"
exec "$RECIPE_DIR/container/run.sh"
