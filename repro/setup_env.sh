#!/usr/bin/env bash
# Run once on the CUDA server before the first evaluation. Does not run inference.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/repro/config.env"
source /root/miniconda3/etc/profile.d/conda.sh
ENV_DIR="$REPRO_HOME/env"
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    conda create -y -p "$ENV_DIR" python=3.10
fi
conda activate "$ENV_DIR"
cd "$ROOT"
python -m pip install -e .
python -m pip install setuptools==69.5.1
python -m pip install flash_attn==2.5.9.post1 --no-build-isolation
python - <<'PY'
import torch, transformers, flash_attn
print('torch', torch.__version__)
print('transformers', transformers.__version__)
print('flash_attn', flash_attn.__version__)
print('CUDA available', torch.cuda.is_available())
PY

