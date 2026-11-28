#!/usr/bin/env bash
# Prefetch CLIP text encoder via hf-mirror (avoids xet CDN timeouts).
set -euo pipefail
BASE="${HF_ENDPOINT:-https://hf-mirror.com}/openai/clip-vit-large-patch14/resolve/main"
DEST="${CLIP_LOCAL_DIR:-/root/gpufree-data/models/clip-vit-large-patch14}"
mkdir -p "$DEST"
for f in config.json model.safetensors tokenizer.json vocab.json merges.txt tokenizer_config.json preprocessor_config.json special_tokens_map.json; do
  if [[ -f "$DEST/$f" ]]; then
    echo "[clip] skip $f"
    continue
  fi
  echo "[clip] GET $f"
  wget -q --show-progress -c -O "$DEST/$f" "$BASE/$f" || curl -L -C - -o "$DEST/$f" "$BASE/$f"
done
echo "[clip] done -> $DEST"
