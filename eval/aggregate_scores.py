#!/usr/bin/env python3
"""This script is used to aggregate the scores from the eval/results directory into a single CSV and Markdown table.


Usage:
  python aggregate_scores.py --results_dir eval/results --out_csv eval/results/merged_scores.csv --out_md eval/results/merged_scores.md

Options:
  --results_dir PATH  Path to eval results directory (default: eval/results)
  --out_csv PATH     Output CSV path (default: eval/results/merged_scores.csv)
  --out_md PATH      Output Markdown table path (default: eval/results/merged_scores.md)
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


SCORE_TXT_RE = re.compile(r"^(?P<prefix>.+)-(?P<judger>.+)_score\.txt$")
ROW_RE = re.compile(
    r"^\s*(?P<idx>\d+)\s+(?P<task>\S+)\s+(?P<acc>[0-9.]+)\s+(?P<pct>[0-9.]+)%\s*$"
)


@dataclass(frozen=True)
class ScoreTable:
    model_declared: str | None
    model_dir: str
    judger: str
    task_to_pct: Dict[str, float]


def _iter_score_files(results_dir: Path) -> Iterable[Path]:
    yield from sorted(results_dir.glob("*/*_score.txt"))


def _infer_model_and_judger(score_path: Path) -> Tuple[str, str]:
    model_dir = score_path.parent.name
    m = SCORE_TXT_RE.match(score_path.name)
    if not m:
        # Fallback: treat everything after first '-' as judger
        stem = score_path.name[: -len("_score.txt")] if score_path.name.endswith("_score.txt") else score_path.stem
        if "-" in stem:
            _, judger = stem.split("-", 1)
        else:
            judger = "unknown"
        return model_dir, judger
    return model_dir, m.group("judger")


def parse_score_txt(score_path: Path) -> ScoreTable:
    model_dir, judger = _infer_model_and_judger(score_path)

    model_declared: str | None = None
    task_to_pct: Dict[str, float] = {}

    with score_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("Model:"):
                model_declared = line.split("Model:", 1)[1].strip() or None
                continue

            m = ROW_RE.match(line)
            if not m:
                continue

            task = m.group("task")
            pct = float(m.group("pct"))
            task_to_pct[task] = pct

    if not task_to_pct:
        raise ValueError(f"Failed to parse any rows from {score_path}")

    return ScoreTable(
        model_declared=model_declared,
        model_dir=model_dir,
        judger=judger,
        task_to_pct=task_to_pct,
    )


def _format_float(x: float | None) -> str:
    if x is None:
        return ""
    # Keep 2 decimals for stability/reading; source already 2dp typically.
    return f"{x:.2f}"


def write_csv(out_path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_markdown_table(out_path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Render values as strings and compute column widths.
    str_rows: List[List[str]] = []
    for r in rows:
        str_rows.append([str(r.get(k, "")) for k in fieldnames])

    widths = [len(k) for k in fieldnames]
    for r in str_rows:
        for i, v in enumerate(r):
            widths[i] = max(widths[i], len(v))

    def fmt_row(vals: Sequence[str]) -> str:
        return "| " + " | ".join(v.ljust(widths[i]) for i, v in enumerate(vals)) + " |"

    header = fmt_row(fieldnames)
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    body = "\n".join(fmt_row(r) for r in str_rows)

    out_path.write_text(header + "\n" + sep + "\n" + body + ("\n" if body else ""), encoding="utf-8")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate eval/results/*/*_score.txt into one merged table.")
    ap.add_argument("--results_dir", default="eval/results", help="Path to eval results directory (default: eval/results)")
    ap.add_argument("--out_csv", default="eval/results/merged_scores.csv", help="Output CSV path")
    ap.add_argument("--out_md", default="eval/results/merged_scores.md", help="Output Markdown table path")
    ap.add_argument(
        "--include_model_declared",
        action="store_true",
        help="Include the 'model_declared' column from the first line (Model: ...)",
    )
    args = ap.parse_args(argv)

    repo_root = Path(os.getcwd())
    results_dir = (repo_root / args.results_dir).resolve()
    score_files = list(_iter_score_files(results_dir))
    if not score_files:
        raise SystemExit(f"No *_score.txt found under {results_dir}")

    tables = [parse_score_txt(p) for p in score_files]

    # Column set = union of all tasks; keep Overall last if present.
    task_names = sorted({t for tb in tables for t in tb.task_to_pct.keys()})
    if "Overall" in task_names:
        task_names = [t for t in task_names if t != "Overall"] + ["Overall"]

    base_cols = ["model", "judger"]
    if args.include_model_declared:
        base_cols.append("model_declared")
    fieldnames = base_cols + task_names

    rows: List[Dict[str, object]] = []
    for tb in sorted(tables, key=lambda x: (x.model_dir, x.judger)):
        row: Dict[str, object] = {
            "model": tb.model_dir,
            "judger": tb.judger,
        }
        if args.include_model_declared:
            row["model_declared"] = tb.model_declared or ""

        for t in task_names:
            row[t] = _format_float(tb.task_to_pct.get(t))
        rows.append(row)

    write_csv(Path(args.out_csv), rows, fieldnames)
    print(f"Wrote CSV to {args.out_csv}")
    write_markdown_table(Path(args.out_md), rows, fieldnames)
    print(f"Wrote Markdown table to {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

