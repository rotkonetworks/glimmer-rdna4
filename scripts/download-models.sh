#!/usr/bin/env bash
set -euo pipefail

# Zero-Python, single-stream sequential Hugging Face downloader for RX 9070 XT.
# Bandwidth rule: every curl download is sequential and passes --limit-rate "${LIMIT_RATE:-6M}".
# Usage: ./scripts/download-models.sh [normal|kfc|abliterated|radiance|all]

VARIANT="${1:-normal}"
CACHE_DIR="${MODELS_DIR:-$HOME/.cache/exl3-rdna4/models}"
LIMIT_RATE="${LIMIT_RATE:-6M}"

NORMAL_REPO="Honkware/Muse-Glimmer-1.5-30B-EXL3-3.5bpw"
KFC_REPO="spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw"
ABLITERATED_REPO="mrv777/Muse-Glimmer-1.5-30B-Abliterated-EXL3-SC-3.50bpw-KV8"
DRAFTER_REPO="aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed"
RADIANCE_REPO="dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance"
RADIANCE_FILE="muse15-iq4r-s-v4-i8head.rad"

mkdir -p "$CACHE_DIR"

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "error: missing required command: $1" >&2
    exit 1
  }
}

require_cmd curl
require_cmd jq

CURL_AUTH=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  CURL_AUTH=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

download_hf_file() {
  local repo="$1"
  local file="$2"
  local dest="$3"
  local out="$dest/$file"

  mkdir -p "$(dirname "$out")"
  if [[ -f "$out" && -s "$out" ]]; then
    echo "  [skip] $file (already exists)"
    return 0
  fi

  echo "  [get]  $file (limit: ${LIMIT_RATE})"
  curl -fL \
    --limit-rate "${LIMIT_RATE:-6M}" \
    --retry 3 \
    --retry-delay 5 \
    --continue-at - \
    "${CURL_AUTH[@]}" \
    -o "$out" \
    "https://huggingface.co/${repo}/resolve/main/${file}"
}

download_hf_repo() {
  local repo="$1"
  local dest="$CACHE_DIR/$(basename "$repo")"
  mkdir -p "$dest"
  echo "==> Downloading $repo -> $dest (sequential, limit=${LIMIT_RATE})"

  local api_url="https://huggingface.co/api/models/${repo}/tree/main?recursive=true"
  local manifest
  manifest="$(curl -fsSL \
    --limit-rate "${LIMIT_RATE:-6M}" \
    --retry 3 \
    "${CURL_AUTH[@]}" \
    "$api_url")"

  local files=()
  while IFS= read -r f; do
    [[ -n "$f" ]] && files+=("$f")
  done < <(jq -r '.[] | select(.type == "file") | .path' <<< "$manifest")

  local file
  for file in "${files[@]}"; do
    case "$file" in
      .gitattributes) continue ;;
    esac
    download_hf_file "$repo" "$file" "$dest"
  done
}

download_normal() {
  download_hf_repo "$NORMAL_REPO"
  download_hf_repo "$DRAFTER_REPO"
}

download_kfc() {
  download_hf_repo "$KFC_REPO"
  download_hf_repo "$DRAFTER_REPO"
}

download_abliterated() {
  download_hf_repo "$ABLITERATED_REPO"
  download_hf_repo "$DRAFTER_REPO"
}

download_radiance() {
  local dest="$CACHE_DIR/$(basename "$RADIANCE_REPO")"
  mkdir -p "$dest"
  echo "==> Downloading $RADIANCE_REPO/$RADIANCE_FILE -> $dest (sequential, limit=${LIMIT_RATE})"
  download_hf_file "$RADIANCE_REPO" "$RADIANCE_FILE" "$dest"
}

case "$VARIANT" in
  normal)
    download_normal
    ;;
  kfc)
    download_kfc
    ;;
  abliterated)
    download_abliterated
    ;;
  radiance)
    download_radiance
    ;;
  all)
    download_normal
    download_kfc
    download_abliterated
    download_radiance
    ;;
  *)
    echo "Usage: $0 [normal|kfc|abliterated|radiance|all]" >&2
    exit 2
    ;;
esac

echo "Done. Weights stored in $CACHE_DIR"
