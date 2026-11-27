"""Adapt the flattened public MME mirror layout to LLaVA question paths.

Creates only symlinks inside benchmark categories. No image, prompt, or answer
contents are changed. Run on the GPU server after extracting the MME archive.
"""

import json
import sys
from pathlib import Path


def main(mme_root):
    images = mme_root / "MME_Benchmark_release_version"
    questions = mme_root / "llava_mme.jsonl"
    entries = [json.loads(line) for line in questions.open(encoding="utf-8")]
    categories = set()
    for entry in entries:
        relative = Path(entry["image"])
        if len(relative.parts) == 3 and relative.parts[1] == "images":
            flat = images / relative.parts[0] / relative.parts[2]
            if not flat.is_file():
                raise RuntimeError(f"Mirror is missing {flat}")
            categories.add(relative.parts[0])
    for category in sorted(categories):
        directory = images / category
        for name in ("images", "questions_answers_YN"):
            link = directory / name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(".", target_is_directory=True)
                print(f"Linked {link} -> .")
    missing = [entry["image"] for entry in entries if not (images / entry["image"]).is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} missing image paths, examples: {missing[:5]}")
    print(f"MME layout OK: {len(entries)} questions, {len(categories)} linked categories")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python prepare_mme_layout.py MME_ROOT")
    main(Path(sys.argv[1]).expanduser().resolve())
