#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/information-horizon/code/upstream
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/information-horizon/env
export OMP_NUM_THREADS=8
log=/root/autodl-tmp/information-horizon/logs/experiment_suite.log
until grep -aq '^DONE textvqa dart_random 192 0' "$log"; do
  if ! kill -0 3448 2>/dev/null; then echo 'First suite failed' >&2; exit 1; fi
  sleep 10
done
for spec in 'mme sweep_random 60 1 16' 'mme sweep_random 60 2 16' 'mme dart_random 192 1' 'mme dart_random 192 2' 'mme dart 64 0' 'mme dart_random 64 0' 'mme dart_vtw 64 0'; do
  echo "START $spec $(date -Is)"
  bash repro/run_eval.sh $spec
  echo "DONE $spec $(date -Is)"
done
