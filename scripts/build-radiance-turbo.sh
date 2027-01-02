#!/usr/bin/env bash
set -euo pipefail

# Zero-Python bare-metal Radiance v2.13.0 + Wave 1-5 builder for AMD RX 9070 XT (gfx1201).
# Clones from the public radiance-ro mirror and applies all 8 Wave 1-5 patches in order.
# Bandwidth rule: any curl download passes --limit-rate "${LIMIT_RATE:-2M}".
#
# Usage: ./scripts/build-radiance-turbo.sh

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
ROCM_ARCH="${ROCM_ARCH:-gfx1201}"
LIMIT_RATE="${LIMIT_RATE:-2M}"

CC_BIN="${CC:-/usr/bin/cc}"
HIP_CLANG="${CMAKE_HIP_COMPILER:-$ROCM_PATH/lib/llvm/bin/clang++}"
CXX_BIN="${CXX:-$HIP_CLANG}"

if [[ ! -x "$HIP_CLANG" ]]; then
  echo "error: AMD ROCm clang++ not found at $HIP_CLANG (install ROCm or set ROCM_PATH)" >&2
  exit 1
fi

RADIANCE_REPO="${RADIANCE_REPO:-https://git.stilldeadco.de/radiance/radiance-ro}"
RADIANCE_TAG="${RADIANCE_TAG:-v2.13.0}"
PATCH_BASE_URL="${PATCH_BASE_URL:-https://raw.githubusercontent.com/bernardolsp/rx-9070-xt-local-ai/main/patches}"

BUILD_ROOT="${RADIANCE_BUILD_ROOT:-$HOME/rotko}"
SRC_DIR="${RADIANCE_SRC_DIR:-$BUILD_ROOT/radiance-2.13.0-src}"
BUILD_DIR="${RADIANCE_BUILD_DIR:-$BUILD_ROOT/radiance-2.13.0-build}"
PATCH_DIR="${RADIANCE_PATCH_DIR:-$BUILD_ROOT/glimmer-rdna4-stage/patches}"
INSTALL_BIN="${RADIANCE_INSTALL_BIN:-$HOME/.local/bin/radiance-turbo}"

WAVE_PATCHES=(
  "radiance-2.13.0-glimmer-turbo.patch"
  "radiance-2.13.0-glimmer-rotkv.patch"
  "radiance-wave3/00a-pr-1561-autochunk-checkpoint-inside.patch"
  "radiance-wave3/00b-pr-1685-dsa-score8-prefill.patch"
  "radiance-wave3/radiance-2.13.0-wave3-full.patch"
  "radiance-wave3/07-pr-1790-pixtral-resize.patch"
  "radiance-wave4/radiance-2.13.0-wave4-delta.patch"
  "radiance-wave5/radiance-2.13.0-wave5-delta.patch"
)

mkdir -p "$BUILD_ROOT" "$PATCH_DIR" "$(dirname "$INSTALL_BIN")"

echo "==> Cloning Radiance ${RADIANCE_TAG} from ${RADIANCE_REPO}"
if [[ ! -d "$SRC_DIR/.git" ]]; then
  git clone --depth 1 --branch "$RADIANCE_TAG" "$RADIANCE_REPO" "$SRC_DIR"
fi

echo "==> Fetching missing Wave 1-5 patches (single-stream, limit=${LIMIT_RATE})"
for rel in "${WAVE_PATCHES[@]}"; do
  out="$PATCH_DIR/$rel"
  if [[ -f "$out" && -s "$out" ]]; then
    echo "  [skip] $rel (already staged)"
  else
    mkdir -p "$(dirname "$out")"
    echo "  [get]  $rel"
    curl -fsSL --limit-rate "${LIMIT_RATE:-2M}" --retry 3 -o "$out" "${PATCH_BASE_URL}/${rel}"
  fi
done

echo "==> Applying Wave 1-5 patches in order"
if git -C "$SRC_DIR" diff --quiet; then
  for rel in "${WAVE_PATCHES[@]}"; do
    echo "  [apply] $rel"
    git -C "$SRC_DIR" apply --check "$PATCH_DIR/$rel"
    git -C "$SRC_DIR" apply "$PATCH_DIR/$rel"
  done
else
  echo "  [skip] source tree already has local modifications; assuming patches are applied"
fi

echo "==> Configuring Radiance (${ROCM_ARCH}, CXX=${CXX_BIN}, HIP=${HIP_CLANG})"
CC="$CC_BIN" CXX="$CXX_BIN" cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="$HIP_CLANG" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
  -DRAD_WITH_HIP=ON \
  -DRAD_GPU_TARGETS="$ROCM_ARCH" \
  -DRAD_WITH_FFMPEG=ON \
  -DRAD_BUILD_TESTS=OFF

echo "==> Building Radiance with Ninja"
ninja -C "$BUILD_DIR"

if [[ -x "$BUILD_DIR/bin/radiance" ]]; then
  if [[ -f "$INSTALL_BIN" && ! -f "$(dirname "$INSTALL_BIN")/radiance-v2.11.0" ]]; then
    cp -a "$INSTALL_BIN" "$(dirname "$INSTALL_BIN")/radiance-v2.11.0"
  fi
  install -m 0755 "$BUILD_DIR/bin/radiance" "${INSTALL_BIN}.new"
  mv -f "${INSTALL_BIN}.new" "$INSTALL_BIN"
  echo "Done. Installed Radiance binary -> ${INSTALL_BIN}"
else
  echo "error: expected binary missing at $BUILD_DIR/bin/radiance" >&2
  exit 1
fi
