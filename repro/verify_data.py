"""Validate that every evaluation question can load its image without a GPU."""

import argparse
import json
from pathlib import Path


def check(question_file: Path, image_root: Path) -> None:
    entries = [json.loads(line) for line in question_file.open(encoding="utf-8")]
    missing = [item["image"] for item in entries if not (image_root / item["image"]).is_file()]
    print(f"{question_file.name}: {len(entries)} questions, {len(missing)} missing images")
    if missing:
        raise SystemExit(f"First missing images: {missing[:5]}")


parser = argparse.ArgumentParser()
parser.add_argument("data_dir", type=Path)
args = parser.parse_args()
root = args.data_dir
check(root / "MME/llava_mme.jsonl", root / "MME/MME_Benchmark_release_version")
textvqa = root / "textvqa"
if (textvqa / "train_images").is_dir():
    check(textvqa / "llava_textvqa_val_v051_ocr.jsonl", textvqa / "train_images")
else:
    print("TextVQA images not yet extracted")

