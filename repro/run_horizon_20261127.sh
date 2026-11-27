#!/usr/bin/env bash
# Run after run_followup_20261127.sh has finished.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-/root/autodl-tmp/information-horizon/results}"
FOLLOWUP_PID="${FOLLOWUP_PID:-5633}"
LOG="${HORIZON_LOG:-/root/autodl-tmp/information-horizon/logs/horizon_suite.log}"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/information-horizon/env
export OMP_NUM_THREADS=8

mkdir -p "$(dirname "$LOG")"
until ! kill -0 "$FOLLOWUP_PID" 2>/dev/null; do
    sleep 10
done

cd "$REPO_ROOT"
for spec in \
    'mme sweep_vtw 60 0 14' \
    'mme sweep_vtw 60 0 15' \
    'mme sweep_vtw 60 0 16' \
    'mme sweep_vtw 60 0 20' \
    'textvqa sweep_vtw 60 0 24'
do
    echo "START $spec $(date -Is)" | tee -a "$LOG"
    bash repro/run_eval.sh $spec 2>&1 | tee -a "$LOG"
    echo "DONE $spec $(date -Is)" | tee -a "$LOG"
done
