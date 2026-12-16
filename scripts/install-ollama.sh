#!/usr/bin/env bash
# Run from the project root. The release archive carries the CPU backend.
set -eu
mkdir -p .runtime/ollama
archive=.runtime/ollama-linux-amd64.tar.zst
if ! sha256sum --check --status docs/evidence/ollama-archive.sha256; then
  curl --fail --location --retry 2 --continue-at - --output "$archive" \
    https://github.com/ollama/ollama/releases/download/v0.40.21/ollama-linux-amd64.tar.zst
fi
sha256sum --check docs/evidence/ollama-archive.sha256
tar --zstd -xf "$archive" -C .runtime/ollama --exclude='*/cuda*' --exclude='*/vulkan*' --exclude='*/rocm*'
