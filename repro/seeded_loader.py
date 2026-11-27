"""Launch the upstream LLaVA evaluator with a repeatable random-pruning seed."""

import os
import random
import runpy

seed = int(os.environ.get("REPRO_SEED", "0"))
random.seed(seed)

import torch  # noqa: E402

torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

runpy.run_module("llava.eval.model_vqa_loader", run_name="__main__")

