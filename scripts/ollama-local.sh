#!/usr/bin/env bash
# Run from the project root on Fedora. Keep the generated identity in this project.
set -eu
project=$(pwd -P)
mkdir -p .runtime/identity .runtime/models
exec bwrap --die-with-parent --ro-bind / / --tmpfs "$HOME" \
  --bind "$project" "$project" --bind "$project/.runtime/identity" "$HOME/.ollama" \
  --dev /dev --proc /proc --tmpfs /tmp --chdir "$project" \
  --setenv OLLAMA_NO_CLOUD 1 --setenv OLLAMA_HOST 127.0.0.1:11434 \
  --setenv OLLAMA_MODELS "$project/.runtime/models" --setenv OLLAMA_NUM_PARALLEL 1 \
  --setenv OLLAMA_MAX_LOADED_MODELS 1 "$project/.runtime/ollama/bin/ollama" serve
