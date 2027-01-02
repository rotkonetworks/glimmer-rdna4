#!/usr/bin/env bash
set -euo pipefail

# Zero-Python bare-metal Radiance turbo builder for AMD RX 9070 XT (gfx1201).
# Checks Codeberg authentication cleanly before cloning v2.13.0 + applying
# radiance-2.13.0-glimmer-turbo.patch, or falls back to the public v2.11.0 fork.
# Bandwidth rule: any curl download passes --limit-rate "${LIMIT_RATE:-6M}".
#
# Usage: ./scripts/build-radiance-turbo.sh [--public-fallback]

PUBLIC_FALLBACK=0
if [[ "${1:-}" == "--public-fallback" ]]; then
  PUBLIC_FALLBACK=1
elif [[ -n "${1:-}" ]]; then
  echo "Usage: $0 [--public-fallback]" >&2
  exit 2
fi

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
HIPCC="${HIPCC:-$ROCM_PATH/bin/hipcc}"
ROCM_ARCH="${ROCM_ARCH:-gfx1201}"
LIMIT_RATE="${LIMIT_RATE:-6M}"

BUILD_ROOT="${RADIANCE_BUILD_DIR:-$HOME/.cache/glimmer-rdna4/radiance-src}"
INSTALL_BIN="${RADIANCE_INSTALL_BIN:-$HOME/.local/bin/radiance}"
PATCH_FILE="${RADIANCE_PATCH_FILE:-$(cd "$(dirname "$0")/.." && pwd)/patches/radiance-2.13.0-glimmer-turbo.patch}"

CODEBERG_REPO="${RADIANCE_CODEBERG_REPO:-https://codeberg.org/radiance/radiance.git}"
RADIANCE_TAG="${RADIANCE_TAG:-v2.13.0}"
PUBLIC_FORK_REPO="${RADIANCE_PUBLIC_REPO:-https://github.com/dannybastos/radiance.git}"
PUBLIC_FORK_TAG="${RADIANCE_PUBLIC_TAG:-v2.11.0}"

if [[ ! -x "$HIPCC" ]]; then
  echo "error: hipcc not found at $HIPCC (install ROCm or set ROCM_PATH)" >&2
  exit 1
fi

has_codeberg_auth() {
  if [[ -n "${CODEBERG_TOKEN:-}" ]]; then
    return 0
  fi
  if [[ -f "$HOME/.netrc" ]] && grep -q "codeberg.org" "$HOME/.netrc" 2>/dev/null; then
    return 0
  fi
  if GIT_TERMINAL_PROMPT=0 git ls-remote --tags "$CODEBERG_REPO" "refs/tags/${RADIANCE_TAG}" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

mkdir -p "$BUILD_ROOT" "$(dirname "$INSTALL_BIN")"

if [[ "$PUBLIC_FALLBACK" -eq 0 ]] && ! has_codeberg_auth; then
  cat <<EOF
No Codeberg authentication detected for ${CODEBERG_REPO} (${RADIANCE_TAG}).

To build Radiance ${RADIANCE_TAG} + radiance-2.13.0-glimmer-turbo.patch:
  1. Export CODEBERG_TOKEN=<your-token> (or add a codeberg.org entry in ~/.netrc)
  2. Re-run: ./scripts/build-radiance-turbo.sh

Alternatively, to build the public ${PUBLIC_FORK_TAG} fork without a Codeberg token:
  ./scripts/build-radiance-turbo.sh --public-fallback
EOF
  exit 0
fi

if [[ "$PUBLIC_FALLBACK" -eq 1 ]]; then
  SRC_DIR="$BUILD_ROOT/radiance-${PUBLIC_FORK_TAG}"
  echo "==> Cloning public Radiance fork ${PUBLIC_FORK_REPO} (${PUBLIC_FORK_TAG})"
  if [[ ! -d "$SRC_DIR/.git" ]]; then
    git clone --depth 1 --branch "$PUBLIC_FORK_TAG" "$PUBLIC_FORK_REPO" "$SRC_DIR"
  fi
else
  SRC_DIR="$BUILD_ROOT/radiance-${RADIANCE_TAG}"
  CLONE_URL="$CODEBERG_REPO"
  if [[ -n "${CODEBERG_TOKEN:-}" ]]; then
    CLONE_URL="${CODEBERG_REPO/https:\/\//https:\/\/oauth2:${CODEBERG_TOKEN}@}"
  fi
  echo "==> Cloning Radiance ${RADIANCE_TAG} from Codeberg"
  if [[ ! -d "$SRC_DIR/.git" ]]; then
    git clone --depth 1 --branch "$RADIANCE_TAG" "$CLONE_URL" "$SRC_DIR"
  fi

  if [[ -f "$PATCH_FILE" ]]; then
    echo "==> Applying ${PATCH_FILE}"
    git -C "$SRC_DIR" apply --check "$PATCH_FILE" && git -C "$SRC_DIR" apply "$PATCH_FILE"
  elif [[ -n "${RADIANCE_PATCH_URL:-}" ]]; then
    local_patch="$BUILD_ROOT/radiance-2.13.0-glimmer-turbo.patch"
    echo "==> Fetching patch from ${RADIANCE_PATCH_URL} (limit: ${LIMIT_RATE})"
    curl -fL --limit-rate "${LIMIT_RATE:-6M}" --retry 3 --continue-at - \
      -o "$local_patch" "$RADIANCE_PATCH_URL"
    git -C "$SRC_DIR" apply --check "$local_patch" && git -C "$SRC_DIR" apply "$local_patch"
  else
    echo "note: patch file not present at ${PATCH_FILE}; building unpatched ${RADIANCE_TAG}"
  fi
fi

echo "==> Building Radiance with ${HIPCC} (ROCM_ARCH=${ROCM_ARCH})"
BUILD_DIR="$SRC_DIR/build-${ROCM_ARCH}"
cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$HIPCC" \
  -DAMDGPU_TARGETS="$ROCM_ARCH" \
  -DGPU_TARGETS="$ROCM_ARCH"

cmake --build "$BUILD_DIR" --parallel "$(nproc)"

if [[ -x "$BUILD_DIR/radiance" ]]; then
  cp -f "$BUILD_DIR/radiance" "$INSTALL_BIN"
  chmod +x "$INSTALL_BIN"
  echo "Done. Installed Radiance binary -> ${INSTALL_BIN}"
else
  echo "Build completed in ${BUILD_DIR}; locate the radiance binary there."
fi
