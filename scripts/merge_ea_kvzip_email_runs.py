#!/usr/bin/env python3
"""Merge multiple ea_kvzip email run CSVs into one checkpoint file.

Prefer successful rows (empty error) over failed rows; if both OK, keep the row
from the later file in --inputs order.

Example:
  python scripts/merge_ea_kvzip_email_runs.py \\
    --inputs "email_dataset_result/ea_kvzip_email_runs (2).csv" \\
             email_dataset_result/ea_kvzip_email_runs_part2.csv \\
    --out email_dataset_result/ea_kvzip_email_runs_merged.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

KEY_COLS = ["query_id", "config", "compression_ratio", "email_id"]
CK_FIELDS = [
    "query_id",
    "query_type",
    "config",
    "method",
    "use_cpt",
    "compression_ratio",
    "email_id",
    "filename",
    "gold",
    "pred_raw",
    "pred_label",
    "latency_ms",
    "error",
]


def _is_ok(error_val) -> bool:
    err = str(error_val if error_val is not None else "").strip().lower()
    return err in ("", "nan")


def merge_runs(paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for i, p in enumerate(paths):
        if not p.is_file():
            raise FileNotFoundError(p)
        df = pd.read_csv(p)
        missing = [c for c in KEY_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"{p} missing columns: {missing}")
        df = df.copy()
        df["_src_idx"] = i
        df["_ok"] = df["error"].map(_is_ok)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(
        ["_ok", "_src_idx"],
        ascending=[False, False],
    )
    merged = combined.drop_duplicates(subset=KEY_COLS, keep="first")
    merged = merged.drop(columns=["_src_idx", "_ok"], errors="ignore")

    for col in CK_FIELDS:
        if col not in merged.columns:
            merged[col] = ""
    merged = merged[CK_FIELDS]
    return merged.sort_values(KEY_COLS).reset_index(drop=True)


def print_progress(df: pd.DataFrame) -> None:
    print(f"Total rows: {len(df)}")
    if "query_id" not in df.columns:
        return
    counts = df.groupby("query_id").size().sort_index()
    print(f"Queries present: {df['query_id'].nunique()} / 20")
    print(counts.to_string())
    err = df["error"].fillna("").astype(str).str.strip()
    n_err = (~err.isin(["", "nan"])).sum()
    print(f"Error rows: {n_err}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Merge ea_kvzip email run checkpoints.")
    p.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        required=True,
        help="Run CSV files (earlier runs first, later runs win on duplicate OK rows).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=root / "email_dataset_result" / "ea_kvzip_email_runs_merged.csv",
    )
    p.add_argument(
        "--copy-tag",
        type=str,
        default="q20_rows0-100_r4",
        help="Also write ea_kvzip_email_runs_{tag}.csv next to --out.",
    )
    args = p.parse_args()

    merged = merge_runs(args.inputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)

    if args.copy_tag:
        tagged = args.out.parent / f"ea_kvzip_email_runs_{args.copy_tag}.csv"
        merged.to_csv(tagged, index=False)
        print(f"Wrote {tagged}")

    print_progress(merged)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
