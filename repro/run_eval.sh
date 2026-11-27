#!/usr/bin/env bash
# Run one LLaVA-1.5-7B condition on MME or TextVQA when a CUDA GPU is available.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/repro/config.env"
DATASET="${1:?Use: run_eval.sh mme|textvqa baseline|dart|dart_random|dart_vtw 192|64 [seed]}"
METHOD="${2:?Missing method}"
BUDGET="${3:?Missing average token budget or sweep save count}"
REPRO_SEED="${4:-0}"
SWEEP_LAYER="${5:-}"
export REPRO_SEED CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

if [[ "$DATASET" != mme && "$DATASET" != textvqa ]]; then echo "Unsupported dataset: $DATASET" >&2; exit 2; fi
if [[ "$METHOD" == sweep_* ]]; then
    [[ "$BUDGET" == 60 && "$SWEEP_LAYER" =~ ^[0-9]+$ ]] || { echo "Sweep needs save count 60 and a layer argument" >&2; exit 2; }
else
    [[ "$BUDGET" == 192 || "$BUDGET" == 64 ]] || { echo "Budget must be 192 or 64" >&2; exit 2; }
fi
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "No NVIDIA GPU detected. Assets are prepared; run this only after GPU allocation." >&2
    exit 3
fi

unset SAVE_NUM_LIST PRUNED_LAYER_LIST METHOD_LLM METHOD_PRE PRUNE_STG REPRO_SWEEP_METHOD REPRO_LEGACY_DART || true
EXTRA_ARGS=()
case "$METHOD:$BUDGET" in
    sweep_dart:60) export SAVE_NUM_LIST="[$BUDGET]" PRUNED_LAYER_LIST="[$SWEEP_LAYER]" METHOD_LLM=DART PRUNE_STG=random_prune REPRO_SWEEP_METHOD=DART; EXTRA_ARGS=(--sparse --pruned_layer "$SWEEP_LAYER" --max_num_trunction "$BUDGET") ;;
    sweep_random:60) export SAVE_NUM_LIST="[$BUDGET]" PRUNED_LAYER_LIST="[$SWEEP_LAYER]" METHOD_LLM=RANDOM PRUNE_STG=random_prune REPRO_SWEEP_METHOD=RANDOM; EXTRA_ARGS=(--sparse --pruned_layer "$SWEEP_LAYER" --max_num_trunction "$BUDGET") ;;
    sweep_vtw:60) export SAVE_NUM_LIST="[$BUDGET]" PRUNED_LAYER_LIST="[$SWEEP_LAYER]" METHOD_LLM=DART PRUNE_STG=VTW REPRO_SWEEP_METHOD=VTW; EXTRA_ARGS=(--sparse --pruned_layer "$SWEEP_LAYER" --max_num_trunction "$BUDGET") ;;
    baseline:*) ;;
    dart_original:192) export REPRO_LEGACY_DART=1; EXTRA_ARGS=(--sparse --pruned_layer 2 --max_num_trunction 167) ;;
    dart_original:64) export REPRO_LEGACY_DART=1; EXTRA_ARGS=(--sparse --pruned_layer 2 --max_num_trunction 29) ;;
    dart:192) export SAVE_NUM_LIST='[167]' PRUNED_LAYER_LIST='[2]' METHOD_LLM=DART PRUNE_STG=random_prune; EXTRA_ARGS=(--sparse --pruned_layer 2 --max_num_trunction 167) ;;
    dart:64) export SAVE_NUM_LIST='[29]' PRUNED_LAYER_LIST='[2]' METHOD_LLM=DART PRUNE_STG=random_prune; EXTRA_ARGS=(--sparse --pruned_layer 2 --max_num_trunction 29) ;;
    dart_random:192) export SAVE_NUM_LIST='[252,38]' PRUNED_LAYER_LIST='[2,20]' METHOD_LLM=DART PRUNE_STG=random_prune; EXTRA_ARGS=(--sparse --pruned_layer 2 --max_num_trunction 252) ;;
    dart_random:64) export SAVE_NUM_LIST='[60,27]' PRUNED_LAYER_LIST='[1,20]' METHOD_LLM=DART PRUNE_STG=random_prune; EXTRA_ARGS=(--sparse --pruned_layer 1 --max_num_trunction 60) ;;
    dart_vtw:192) export SAVE_NUM_LIST='[260,0]' PRUNED_LAYER_LIST='[2,21]' METHOD_LLM=DART PRUNE_STG=VTW; EXTRA_ARGS=(--sparse --pruned_layer 2 --max_num_trunction 260) ;;
    dart_vtw:64) export SAVE_NUM_LIST='[60,0]' PRUNED_LAYER_LIST='[1,26]' METHOD_LLM=DART PRUNE_STG=VTW; EXTRA_ARGS=(--sparse --pruned_layer 1 --max_num_trunction 60) ;;
    *) echo "Unsupported method/budget: $METHOD/$BUDGET" >&2; exit 2 ;;
esac

case "$DATASET" in
    mme)
        QUESTION_FILE="$DATA_DIR/MME/llava_mme.jsonl"
        IMAGE_DIR="$DATA_DIR/MME/MME_Benchmark_release_version"
        ;;
    textvqa)
        QUESTION_FILE="$DATA_DIR/textvqa/llava_textvqa_val_v051_ocr.jsonl"
        IMAGE_DIR="$DATA_DIR/textvqa/train_images"
        ;;
esac
for asset in "$MODEL_DIR/config.json" "$QUESTION_FILE" "$IMAGE_DIR"; do
    if [[ ! -e "$asset" ]]; then echo "Missing asset: $asset" >&2; exit 4; fi
done

if [[ "$METHOD" == sweep_* ]]; then
    RUN_ID="${DATASET}_${METHOD}_layer${SWEEP_LAYER}_save${BUDGET}_seed${REPRO_SEED}"
else
    RUN_ID="${DATASET}_${METHOD}_avg${BUDGET}_seed${REPRO_SEED}"
fi
ANSWERS="$RESULTS_DIR/$RUN_ID/answers.jsonl"
LOG="$RESULTS_DIR/$RUN_ID/run.log"
mkdir -p "$(dirname "$ANSWERS")"
if [[ -e "$ANSWERS" ]]; then echo "Answer file exists: $ANSWERS" >&2; exit 5; fi
cd "$REPO_ROOT"
echo "run=$RUN_ID model=$MODEL_DIR commit=$(git rev-parse HEAD)" | tee "$LOG"
python repro/seeded_loader.py \
    --model-path "$MODEL_DIR" \
    --question-file "$QUESTION_FILE" \
    --image-folder "$IMAGE_DIR" \
    --answers-file "$ANSWERS" \
    --temperature 0 --conv-mode vicuna_v1 \
    --attn_implementation "$ATTN_BACKEND" \
    --image_token_start_index 35 --image_token_length 576 \
    --pivot_image_token 4 --pivot_text_token 4 \
    "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG"

if [[ "$DATASET" == textvqa ]]; then
    ANNOTATION="$DATA_DIR/textvqa/TextVQA_0.5.1_val.json"
    [[ -f "$ANNOTATION" ]] || { echo "Missing TextVQA annotation: $ANNOTATION" >&2; exit 4; }
    python -m llava.eval.eval_textvqa --annotation-file "$ANNOTATION" --result-file "$ANSWERS" 2>&1 | tee "$RESULTS_DIR/$RUN_ID/score.log"
else
    MME_WORK="$RESULTS_DIR/$RUN_ID/mme_eval"
    mkdir -p "$MME_WORK/answers" "$MME_WORK/eval_tool/answers"
    ln -s "$IMAGE_DIR" "$MME_WORK/MME_Benchmark_release_version"
    ln -s "$ANSWERS" "$MME_WORK/answers/$RUN_ID.jsonl"
    (
        cd "$MME_WORK"
        python "$REPO_ROOT/repro/mme_eval/convert_answer_to_mme.py" --experiment "$RUN_ID"
        python "$REPO_ROOT/repro/mme_eval/calculation.py" --results_dir "eval_tool/answers/$RUN_ID"
    ) 2>&1 | tee "$RESULTS_DIR/$RUN_ID/score.log"
fi
echo "Answers: $ANSWERS"

