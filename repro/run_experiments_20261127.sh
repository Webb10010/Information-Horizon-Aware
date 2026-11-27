#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/information-horizon/code/upstream
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/information-horizon/env
export OMP_NUM_THREADS=8
baseline=/root/autodl-tmp/information-horizon/results/mme_dart_avg192_seed0/score.log
while [[ ! -f "$baseline" ]]; do
  if ! kill -0 3130 2>/dev/null; then echo 'DART failed before scoring' >&2; exit 1; fi
  sleep 10
done
for spec in 'mme dart_random 192 0' 'mme dart_vtw 192 0' 'mme sweep_dart 60 0 16' 'mme sweep_random 60 0 16' 'textvqa baseline 192 0' 'textvqa dart_random 192 0'; do
  echo "START $spec $(date -Is)"
  bash repro/run_eval.sh $spec
  echo "DONE $spec $(date -Is)"
done
