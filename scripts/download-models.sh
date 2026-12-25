#!/usr/bin/env bash
set -euo pipefail

# Zero-Python downloader for Muse-Glimmer-1.5-30B EXL3 + DFlash2 drafter.
# Usage: ./scripts/download-models.sh [3.5|3.0|all]

VARIANT="${1:-3.5}"
CACHE_DIR="${MODELS_DIR:-$HOME/.cache/exl3-rdna4/models}"
mkdir -p "$CACHE_DIR"

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "error: missing required command: $1" >&2
    exit 1
  }
}

require_cmd curl
require_cmd jq

download_hf_repo() {
  local repo="$1"
  local dest="$CACHE_DIR/$(basename "$repo")"
  mkdir -p "$dest"
  echo "==> Downloading $repo -> $dest"

  local api_url="https://huggingface.co/api/models/${repo}/tree/main"
  curl -fsSL "$api_url" | jq -r '.[] | select(.type == "file") | .path' | while IFS= read -r file; do
    local out="$dest/$file"
    mkdir -p "$(dirname "$out")"
    if [[ -f "$out" && -s "$out" ]]; then
      echo "  [skip] $file (already exists)"
      continue
    fi
    echo "  [get]  $file"
    curl -fL --retry 3 --continue-at - \
      -o "$out" \
      "https://huggingface.co/${repo}/resolve/main/${file}"
  done
}

case "$VARIANT" in
  3.5|glimmer35)
    download_hf_repo "Honkware/Muse-Glimmer-1.5-30B-exl3-3.5bpw"
    download_hf_repo "aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed"
    ;;
  3.0|glimmer|glimmer30)
    download_hf_repo "Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw"
    download_hf_repo "aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed"
    ;;
  all)
    download_hf_repo "Honkware/Muse-Glimmer-1.5-30B-exl3-3.5bpw"
    download_hf_repo "Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw"
    download_hf_repo "aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed"
    ;;
  *)
    echo "Usage: $0 [3.5|3.0|all]" >&2
    exit 2
    ;;
esac

echo "Done. Weights stored in $CACHE_DIR"
