#!/usr/bin/env python3
"""Tables and plots for EA/KVzip on reviews_1000 (n=1000, no CPT only)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLE_DIR = ROOT / "benchmarks" / "movie_eval" / "tables"
FIG_DIR = ROOT / "benchmarks" / "movie_eval" / "figures"


def load_n1000_no_cpt(summary_path: Path) -> pd.DataFrame:
    df = pd.read_csv(summary_path)
    df["n"] = pd.to_numeric(df["n"], errors="coerce")
    df["use_cpt"] = df["use_cpt"].map(
        lambda x: str(x).strip().lower() in ("true", "1", "yes")
    )
    out = df[(df["n"] == 1000) & (~df["use_cpt"])].copy()
    if out.empty:
        raise SystemExit(
            f"No rows with n=1000 and use_cpt=False in {summary_path}. "
            "Expected ea_cpt_0 / kvzip_cpt_0 configs."
        )
    out["compression_ratio"] = out["compression_ratio"].astype(float)
    out["method"] = out["method"].astype(str)
    return out.sort_values(["method", "compression_ratio"]).reset_index(drop=True)


def pivot_metric(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return (
        df.pivot(index="compression_ratio", columns="method", values=col)
        .sort_index()
        .rename(columns={"ea": "EA", "kvzip": "KVzip"})
    )


def write_tables(df: pd.DataFrame, table_dir: Path, model_label: str, tag: str) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"ea_kvzip_{tag}" if tag else "ea_kvzip_1000"
    long = df[
        ["method", "compression_ratio", "accuracy", "f1_macro", "latency_ms_mean", "n"]
    ].copy()
    long.to_csv(table_dir / f"{prefix}_long.csv", index=False)

    for name, col in [
        ("f1_macro", "f1_macro"),
        ("accuracy", "accuracy"),
        ("latency_ms", "latency_ms_mean"),
    ]:
        pivot_metric(df, col).to_csv(table_dir / f"{prefix}_{name}_pivot.csv")

    f1 = pivot_metric(df, "f1_macro")
    acc = pivot_metric(df, "accuracy")
    lat = pivot_metric(df, "latency_ms_mean")

    def md_pivot(p: pd.DataFrame, title: str, fmt: str = ".4f") -> str:
        lines = [
            f"### {title}",
            "",
            "| ratio | " + " | ".join(p.columns) + " |",
            "|---|" + "|".join(["---"] * len(p.columns)) + "|",
        ]
        for idx, row in p.iterrows():
            cells = [format(float(row[c]), fmt) if pd.notna(row[c]) else "" for c in p.columns]
            lines.append("| " + " | ".join([str(idx)] + cells) + " |")
        return "\n".join(lines)

    md = "\n".join(
        [
            f"# EA vs KVzip — reviews_1000 (n=1000, no CPT)",
            "",
            f"- Model: {model_label}",
            "- Compression ratios: 0.2, 0.4, 0.6, 0.8",
            "",
            md_pivot(f1, "Macro F1"),
            "",
            md_pivot(acc, "Accuracy"),
            "",
            md_pivot(lat, "Mean latency (ms)", fmt=".1f"),
            "",
            "## Combined",
            "",
            "| ratio | EA Acc | EA F1 | KVzip Acc | KVzip F1 | EA ms | KVzip ms |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            "",
        ]
    )
    for ratio in sorted(long["compression_ratio"].unique()):
        ea_row = long[(long["compression_ratio"] == ratio) & (long["method"] == "ea")].iloc[0]
        kz_row = long[(long["compression_ratio"] == ratio) & (long["method"] == "kvzip")].iloc[0]
        md += (
            f"| {ratio} | {ea_row['accuracy']:.3f} | {ea_row['f1_macro']:.4f} | "
            f"{kz_row['accuracy']:.3f} | {kz_row['f1_macro']:.4f} | "
            f"{ea_row['latency_ms_mean']:.1f} | {kz_row['latency_ms_mean']:.1f} |\n"
        )

    md_path = table_dir / f"{prefix}_results_table.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"Wrote {md_path}")


def plot_curves(df: pd.DataFrame, fig_dir: Path, model_label: str, tag: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"ea_kvzip_{tag}" if tag else "ea_kvzip_1000"
    ratios = sorted(df["compression_ratio"].unique())
    styles = {
        "ea": {"color": "#ff7f0e", "marker": "s", "label": "EA"},
        "kvzip": {"color": "#d62728", "marker": "D", "label": "KVzip"},
    }

    acc_min = max(0.0, float(df["accuracy"].min()) - 0.02)
    acc_max = min(1.0, float(df["accuracy"].max()) + 0.01)
    f1_min = max(0.0, float(df["f1_macro"].min()) - 0.02)
    f1_max = min(1.0, float(df["f1_macro"].max()) + 0.01)

    specs = [
        ("f1_macro", "Macro F1", "F1-Macro", f1_min, f1_max),
        ("accuracy", "Accuracy", "Accuracy", acc_min, acc_max),
        ("latency_ms_mean", "Mean latency", "Latency (ms/sample)", None, None),
    ]

    for col, title, ylabel, ymin, ymax in specs:
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in ("ea", "kvzip"):
            sub = df[df["method"] == method].sort_values("compression_ratio")
            ax.plot(
                sub["compression_ratio"],
                sub[col],
                marker=styles[method]["marker"],
                linewidth=2.5,
                markersize=8,
                color=styles[method]["color"],
                label=styles[method]["label"],
            )
        ax.set_title(
            f"{model_label} — reviews_1000 (n=1000, no CPT): {title} vs compression ratio",
            fontsize=13,
        )
        ax.set_xlabel("Compression ratio", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xticks(ratios)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(loc="best")
        if ymin is not None:
            ax.set_ylim(ymin, ymax)
        out = fig_dir / f"{prefix}_{col}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, title in zip(axes, ["f1_macro", "accuracy"], ["Macro F1", "Accuracy"]):
        for method in ("ea", "kvzip"):
            sub = df[df["method"] == method].sort_values("compression_ratio")
            ax.plot(
                sub["compression_ratio"],
                sub[col],
                marker=styles[method]["marker"],
                linewidth=2.5,
                markersize=7,
                color=styles[method]["color"],
                label=styles[method]["label"],
            )
        ax.set_title(title)
        ax.set_xlabel("Compression ratio")
        ax.set_xticks(ratios)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend()
        if col == "f1_macro":
            ax.set_ylim(f1_min, f1_max)
        else:
            ax.set_ylim(acc_min, acc_max)
    fig.suptitle(f"{model_label} — EA vs KVzip (reviews_1000, n=1000, no CPT)", fontsize=13)
    fig.tight_layout()
    combo = fig_dir / f"{prefix}_metrics.png"
    fig.savefig(combo, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {combo}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "ea_kvzip_summary.csv",
        help="ea_kvzip_summary.csv path",
    )
    p.add_argument(
        "--model",
        type=str,
        default="Qwen2.5-0.5B-Instruct",
        help="Model label for plot titles and markdown tables",
    )
    p.add_argument(
        "--tag",
        type=str,
        default="",
        help="Output filename tag (e.g. llama32_1b -> ea_kvzip_llama32_1b_metrics.png). Empty = ea_kvzip_1000_*",
    )
    p.add_argument("--table-dir", type=Path, default=TABLE_DIR)
    p.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    p.add_argument("--copy-to-output", action="store_true", help="Copy filtered CSV to ea_kvzip_output/")
    args = p.parse_args()

    df = load_n1000_no_cpt(args.summary)
    if args.copy_to_output:
        out_dir = ROOT / "ea_kvzip_output"
        if args.tag:
            out_dir = ROOT / f"ea_kvzip_output_{args.tag}"
        out = out_dir / "ea_kvzip_summary_1000_no_cpt.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"Wrote {out}")

    write_tables(df, args.table_dir, model_label=args.model, tag=args.tag)
    plot_curves(df, args.fig_dir, model_label=args.model, tag=args.tag)
    print("\n--- n=1000, no CPT ---")
    print(pivot_metric(df, "f1_macro").to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
