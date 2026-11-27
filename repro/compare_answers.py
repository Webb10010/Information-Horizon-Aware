#!/usr/bin/env python3
"""Compare two LLaVA answer files by question ID."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_answers(path: Path) -> dict[str, str]:
    answers: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = f'{row["question_id"]}\0{row["prompt"]}'
            answers[key] = row["text"].strip()
    return answers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()

    first = load_answers(args.first)
    second = load_answers(args.second)
    common = sorted(first.keys() & second.keys())
    transitions = Counter((first[key], second[key]) for key in common)
    changed = sum(count for (left, right), count in transitions.items() if left != right)

    print(f"first={args.first}")
    print(f"second={args.second}")
    print(f"common={len(common)} changed={changed} unchanged={len(common) - changed}")
    for (left, right), count in transitions.most_common(20):
        print(f"{left!r} -> {right!r}: {count}")


if __name__ == "__main__":
    main()
