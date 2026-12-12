#!/bin/bash
set -eu
mkdir -p models/gpt2
for file in tokenizer.json tokenizer_config.json config.json vocab.json merges.txt model.safetensors; do
    dest="models/gpt2/$file"
    if [ ! -s "$dest" ]; then
        curl -fsSL --retry 5 -C - -o "$dest.part" "https://huggingface.co/openai-community/gpt2/resolve/main/$file"
        mv "$dest.part" "$dest"
    fi
done
