#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/repro/config.env"
CLIP_DIR="$REPRO_HOME/models/clip-vit-large-patch14-336"
echo "Repository: $ROOT"
echo "Commit: $(git -C "$ROOT" rev-parse HEAD)"
echo "Model: $MODEL_DIR"
for file in config.json pytorch_model.bin.index.json pytorch_model-00001-of-00002.bin pytorch_model-00002-of-00002.bin tokenizer.model mm_projector.bin; do
    [[ -s "$MODEL_DIR/$file" ]] || { echo "MISSING: $MODEL_DIR/$file"; exit 1; }
    ls -lh "$MODEL_DIR/$file"
done
[[ "$(stat -c %s "$MODEL_DIR/pytorch_model-00001-of-00002.bin")" == 9976634558 ]] || { echo "First weight shard has unexpected size"; exit 1; }
[[ "$(stat -c %s "$MODEL_DIR/pytorch_model-00002-of-00002.bin")" == 3542276251 ]] || { echo "Second weight shard has unexpected size"; exit 1; }
for file in config.json preprocessor_config.json pytorch_model.bin; do
    [[ -s "$CLIP_DIR/$file" ]] || { echo "MISSING: $CLIP_DIR/$file"; exit 1; }
done
grep -Fq "\"mm_vision_tower\": \"$CLIP_DIR\"" "$MODEL_DIR/config.json" || { echo "LLaVA vision tower is not pointed at local CLIP weights"; exit 1; }
echo "CLIP vision tower available: $CLIP_DIR"
for file in "$DATA_DIR/MME/llava_mme.jsonl" "$DATA_DIR/MME/MME_Benchmark_release_version"; do
    [[ -e "$file" ]] || { echo "MISSING: $file"; exit 1; }
done
echo "MME available"
"/root/miniconda3/bin/python" "$ROOT/repro/verify_data.py" "$DATA_DIR"
if [[ -f "$DATA_DIR/textvqa/llava_textvqa_val_v051_ocr.jsonl" && -d "$DATA_DIR/textvqa/train_images" && -f "$DATA_DIR/textvqa/TextVQA_0.5.1_val.json" ]]; then
    echo "TextVQA available"
else
    echo "TextVQA not yet available"
fi
echo "No model inference was performed by this check."
