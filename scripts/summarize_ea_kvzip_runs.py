"""Aggregate ea_kvzip_runs.csv into ea_kvzip_summary.csv."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def summarize_runs(runs_path: Path, summary_path: Path) -> pd.DataFrame:
    runs = pd.read_csv(runs_path)
    runs["error"] = runs["error"].fillna("").astype(str).str.strip()
    ok = runs[(runs["error"] == "") | (runs["error"].str.lower() == "nan")].copy()
    ok = ok[ok["pred_label"].notna() & (ok["pred_label"].astype(str).str.len() > 0)]

    rows = []
    for cfg in sorted(ok["config"].unique()):
        for r in sorted(ok["compression_ratio"].unique(), key=float):
            part = ok[(ok["config"] == cfg) & (ok["compression_ratio"].astype(float) == float(r))].copy()
            if len(part) == 0:
                continue
            y_true = part["gold"].astype(str).tolist()
            y_pred = part["pred_label"].astype(str).tolist()
            try:
                acc = float(accuracy_score(y_true, y_pred))
            except Exception:
                acc = float("nan")
            try:
                f1m = float(f1_score(y_true, y_pred, average="macro"))
            except Exception:
                f1m = float("nan")
            rows.append(
                {
                    "config": cfg,
                    "method": part["method"].iloc[0],
                    "use_cpt": part["use_cpt"].iloc[0],
                    "compression_ratio": float(r),
                    "accuracy": acc,
                    "f1_macro": f1m,
                    "latency_ms_mean": float(part["latency_ms"].astype(float).mean()),
                    "n": int(len(part)),
                }
            )

    summary = (
        pd.DataFrame(rows)
        .sort_values(["method", "use_cpt", "compression_ratio"])
        .reset_index(drop=True)
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    return summary


def print_coverage(runs_path: Path, expected_reviews: int = 1000) -> None:
    runs = pd.read_csv(runs_path)
    runs["error"] = runs["error"].fillna("").astype(str).str.strip()
    ok = runs[(runs["error"] == "") | (runs["error"].str.lower() == "nan")]
    ok = ok[ok["pred_label"].notna() & (ok["pred_label"].astype(str).str.len() > 0)]
    if "use_cpt" in ok.columns:
        ok = ok[ok["use_cpt"].astype(str).str.lower().isin(("false", "0", ""))]
    n_rows = ok["row_id"].astype(int).nunique()
    n_configs = ok["config"].nunique() if "config" in ok.columns else 0
    n_ratios = ok["compression_ratio"].nunique() if "compression_ratio" in ok.columns else 0
    expected_cells = expected_reviews * max(n_configs, 1) * max(n_ratios, 1)
    print(f"Coverage: {n_rows}/{expected_reviews} reviews, {len(ok)}/{expected_cells} successful cells")
    if n_rows < expected_reviews:
        have = set(ok["row_id"].astype(int).tolist())
        missing = sorted(set(range(expected_reviews)) - have)
        print("Missing row_id (first 20):", missing[:20], ("..." if len(missing) > 20 else ""))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=root / "ea_kvzip_output" / "ea_kvzip_runs.csv")
    p.add_argument("--out", type=Path, default=root / "ea_kvzip_output" / "ea_kvzip_summary.csv")
    p.add_argument("--copy-to-root", action="store_true", help="Also write repo-root ea_kvzip_summary.csv")
    p.add_argument("--expected-reviews", type=int, default=1000)
    args = p.parse_args()

    if not args.runs.is_file():
        raise SystemExit(f"Runs file not found: {args.runs}")

    summary = summarize_runs(args.runs, args.out)
    print_coverage(args.runs, expected_reviews=args.expected_reviews)
    print(summary.to_string(index=False))
    print(f"\nWrote {args.out} ({len(summary)} rows)")

    if args.copy_to_root:
        root_summary = root / "ea_kvzip_summary.csv"
        summary.to_csv(root_summary, index=False)
        print(f"Wrote {root_summary}")


if __name__ == "__main__":
    main()
