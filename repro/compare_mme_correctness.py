#!/usr/bin/env python3
"""Compare per-question MME correctness for two converted result sets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path


def normalize_prediction(text: str) -> str:
    lowered = text.strip().lower()
    if lowered in {"yes", "no"}:
        return lowered
    prefix = lowered[:4]
    if "yes" in prefix:
        return "yes"
    if "no" in prefix:
        return "no"
    return "other"


def resolve_converted_dir(run_dir: Path) -> Path:
    nested = run_dir / "mme_eval" / "eval_tool" / "answers" / run_dir.name
    if nested.is_dir():
        return nested
    if (run_dir / "existence.txt").is_file():
        return run_dir
    raise FileNotFoundError(f"Cannot find converted MME answers under {run_dir}")


def load(run_dir: Path) -> dict[tuple[str, str, str], tuple[str, str]]:
    converted = resolve_converted_dir(run_dir)
    rows: dict[tuple[str, str, str], tuple[str, str]] = {}
    for path in converted.glob("*.txt"):
        category = path.stem
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                file_name, question, ground_truth, prediction = line.rstrip("\n").split("\t")
                rows[(category, file_name, question)] = (
                    ground_truth.lower(),
                    normalize_prediction(prediction),
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()

    first = load(args.first)
    second = load(args.second)
    common = sorted(first.keys() & second.keys())
    transitions: Counter[tuple[bool, bool]] = Counter()
    category_changes: dict[str, Counter[tuple[bool, bool]]] = defaultdict(Counter)

    for key in common:
        first_correct = first[key][0] == first[key][1]
        second_correct = second[key][0] == second[key][1]
        transitions[first_correct, second_correct] += 1
        category_changes[key[0]][first_correct, second_correct] += 1

    print(f"common={len(common)}")
    print(f"correct->correct={transitions[True, True]}")
    print(f"correct->wrong={transitions[True, False]}")
    print(f"wrong->correct={transitions[False, True]}")
    print(f"wrong->wrong={transitions[False, False]}")
    print("category correct->wrong / wrong->correct:")
    for category in sorted(category_changes):
        counts = category_changes[category]
        print(f"  {category}: {counts[True, False]} / {counts[False, True]}")


if __name__ == "__main__":
    main()
