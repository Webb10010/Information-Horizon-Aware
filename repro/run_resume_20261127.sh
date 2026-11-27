#!/usr/bin/env bash
# Recover the seed-2 score and continue after the shell was edited mid-run.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_ROOT="/root/autodl-tmp/information-horizon/results"
DATA_ROOT="/root/autodl-tmp/information-horizon/data"
LOG="/root/autodl-tmp/information-horizon/logs/resume_suite.log"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/information-horizon/env
export OMP_NUM_THREADS=8

score_mme_existing() {
    local run_id="$1"
    local answer_file="$RESULTS_ROOT/$run_id/answers.jsonl"
    local score_file="$RESULTS_ROOT/$run_id/score.log"
    local mme_work="$RESULTS_ROOT/$run_id/mme_eval"
    local image_root="$DATA_ROOT/MME/MME_Benchmark_release_version"

    [[ -f "$answer_file" ]] || { echo "Missing answers: $answer_file" >&2; return 1; }
    [[ ! -f "$score_file" ]] || return 0

    mkdir -p "$mme_work/answers" "$mme_work/eval_tool/answers"
    [[ -e "$mme_work/MME_Benchmark_release_version" ]] || ln -s "$image_root" "$mme_work/MME_Benchmark_release_version"
    [[ -e "$mme_work/answers/$run_id.jsonl" ]] || ln -s "$answer_file" "$mme_work/answers/$run_id.jsonl"
    (
        cd "$mme_work"
        python "$REPO_ROOT/repro/mme_eval/convert_answer_to_mme.py" --experiment "$run_id"
        python "$REPO_ROOT/repro/mme_eval/calculation.py" --results_dir "eval_tool/answers/$run_id"
    ) 2>&1 | tee "$score_file"
}

mkdir -p "$(dirname "$LOG")"
cd "$REPO_ROOT"

echo "SCORE mme_sweep_random_layer16_save60_seed2 $(date -Is)" | tee -a "$LOG"
score_mme_existing mme_sweep_random_layer16_save60_seed2

for spec in \
    'mme dart_random 192 1' \
    'mme dart_random 192 2' \
    'mme dart 64 0' \
    'mme dart_random 64 0' \
    'mme dart_vtw 64 0'
do
    echo "START $spec $(date -Is)" | tee -a "$LOG"
    bash repro/run_eval.sh $spec 2>&1 | tee -a "$LOG"
    echo "DONE $spec $(date -Is)" | tee -a "$LOG"
done

bash repro/run_horizon_20261127.sh
