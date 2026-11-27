#!/usr/bin/env python3
"""Summarize completed MME and TextVQA runs from their score logs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_root", type=Path)
    args = parser.parse_args()

    for score_path in sorted(args.results_root.glob("*/score.log")):
        text = score_path.read_text(encoding="utf-8", errors="replace")
        mme_parts = [
            float(value)
            for value in re.findall(r"total score:\s*([0-9.]+)", text)
        ]
        textvqa = re.findall(r"Accuracy:\s*([0-9.]+%)", text)

        if mme_parts:
            print(f"{score_path.parent.name}: MME={sum(mme_parts):.6f}")
        elif textvqa:
            print(f"{score_path.parent.name}: TextVQA={textvqa[-1]}")
        else:
            print(f"{score_path.parent.name}: UNPARSED")


if __name__ == "__main__":
    main()
