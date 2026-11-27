"""Point LLaVA's vision tower at the separately downloaded local CLIP weights."""

import json
from pathlib import Path

home = Path("/root/autodl-tmp/information-horizon")
llava = home / "models/llava-v1.5-7b"
clip = home / "models/clip-vit-large-patch14-336"
config_path = llava / "config.json"
backup = llava / "config.original.json"

for name in ("config.json", "preprocessor_config.json", "pytorch_model.bin"):
    if not (clip / name).is_file():
        raise SystemExit(f"CLIP file missing: {clip / name}")

config = json.loads(config_path.read_text())
if not backup.exists():
    backup.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
config["mm_vision_tower"] = str(clip)
config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
print(f"mm_vision_tower = {config['mm_vision_tower']}")

