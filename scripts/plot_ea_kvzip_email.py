#!/usr/bin/env python3
"""Summarize and plot EA/KVzip email_dataset runs (filter F1, extract accuracy)."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GT_DIR = ROOT / "email_dataset" / "email_dataset" / "ground_truth"
FILTER_IDS = {f"query_{i:03d}" for i in range(10)}


def _norm(s: str) -> str:
    s = str(s).strip().lower().strip("\"'")
    return s.strip(".,;:!?()[]")


def parse_yes_no(pred: str) -> str | None:
    t = _norm(pred)
    if t in ("1", "true", "yes"):
        return "yes"
    if t in ("0", "false", "no"):
        return "no"
    if re.search(r"\byes\b", t):
        return "yes"
    if re.search(r"\bno\b", t):
        return "no"
    return None


def load_positives(qid: str) -> set[int]:
    gtdf = pd.read_csv(GT_DIR / f"{qid}.csv", dtype=str)
    col = [c for c in gtdf.columns if c.startswith("_index_")][0]
    return set(gtdf[col].astype(int))


def filter_prf1(df: pd.DataFrame, positives: set[int]) -> dict:
    y_true, y_pred = [], []
    unresolved = 0
    for _, r in df.iterrows():
        pred = parse_yes_no(str(r["pred_label"]))
        if pred is None:
            unresolved += 1
            continue
        eid = int(r["email_id"])
        y_true.append(eid in positives)
        y_pred.append(pred == "yes")
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "n": len(y_true),
        "unresolved": unresolved,
    }


def extract_acc(df: pd.DataFrame) -> dict:
    hit = total = unresolved = 0
    for _, r in df.iterrows():
        pred = _norm(r["pred_label"])
        gold = _norm(r["gold"])
        if not pred:
            unresolved += 1
            continue
        total += 1
        if pred == gold:
            hit += 1
    return {
        "accuracy": hit / total if total else float("nan"),
        "n": total,
        "unresolved": unresolved,
    }


def summarize_runs(runs_path: Path) -> pd.DataFrame:
    runs = pd.read_csv(runs_path)
    runs["error"] = runs["error"].fillna("").astype(str).str.strip()
    ok = runs[(runs["error"] == "") | (runs["error"].str.lower() == "nan")].copy()
    ok = ok[ok["pred_label"].astype(str).str.len() > 0]

    pos_cache: dict[str, set[int]] = {}
    rows = []
    for qid in sorted(ok["query_id"].unique()):
        qpart = ok[ok["query_id"] == qid]
        qtype = str(qpart["query_type"].iloc[0])
        if qtype == "filter" or qid in FILTER_IDS:
            if qid not in pos_cache:
                pos_cache[qid] = load_positives(qid)
        for cfg in qpart["config"].unique():
            for ratio in sorted(qpart["compression_ratio"].unique(), key=float):
                part = qpart[
                    (qpart["config"] == cfg)
                    & (qpart["compression_ratio"].astype(float) == float(ratio))
                ]
                if part.empty:
                    continue
                base = {
                    "query_id": qid,
                    "query_type": "filter" if qid in FILTER_IDS else "extract",
                    "config": cfg,
                    "method": part["method"].iloc[0],
                    "compression_ratio": float(ratio),
                    "latency_ms_mean": float(part["latency_ms"].astype(float).mean()),
                }
                if base["query_type"] == "filter":
                    rows.append({**base, **filter_prf1(part, pos_cache[qid])})
                else:
                    rows.append({**base, **extract_acc(part)})
    return pd.DataFrame(rows)


def macro_by_method(summary: pd.DataFrame, qtype: str, metric: str) -> pd.DataFrame:
    sub = summary[summary["query_type"] == qtype]
    if metric not in sub.columns:
        return pd.DataFrame()
    return (
        sub.groupby(["method", "compression_ratio"], as_index=False)[metric]
        .mean()
        .sort_values(["method", "compression_ratio"])
    )


def plot_macro(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    styles = {
        "ea": {"color": "#ff7f0e", "marker": "s", "label": "EA"},
        "kvzip": {"color": "#d62728", "marker": "D", "label": "KVzip"},
    }
    ratios = sorted(df["compression_ratio"].unique())
    for method in ("ea", "kvzip"):
        sub = df[df["method"] == method].sort_values("compression_ratio")
        if sub.empty:
            continue
        ax.plot(
            sub["compression_ratio"],
            sub[metric],
            marker=styles[method]["marker"],
            linewidth=2.5,
            markersize=8,
            color=styles[method]["color"],
            label=styles[method]["label"],
        )
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Compression ratio")
    ax.set_ylabel(ylabel)
    ax.set_xticks(ratios)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best")
    if metric in ("f1", "accuracy", "precision", "recall"):
        ax.set_ylim(0, min(1.05, ax.get_ylim()[1] + 0.05))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_per_query_f1(summary: pd.DataFrame, out_path: Path, title: str) -> None:
    filt = summary[summary["query_type"] == "filter"]
    if filt.empty:
        return
    queries = sorted(filt["query_id"].unique())
    fig, axes = plt.subplots(2, 5, figsize=(16, 6), sharex=True, sharey=True)
    for ax, qid in zip(axes.flat, queries):
        for method, color, mk in [("ea", "#ff7f0e", "s"), ("kvzip", "#d62728", "D")]:
            sub = filt[(filt["query_id"] == qid) & (filt["method"] == method)].sort_values(
                "compression_ratio"
            )
            if sub.empty:
                continue
            ax.plot(sub["compression_ratio"], sub["f1"], marker=mk, color=color, label=method)
        ax.set_title(qid, fontsize=9)
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("ratio")
    axes[0, 0].set_ylabel("F1")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def print_progress(runs_path: Path) -> None:
    df = pd.read_csv(runs_path)
    err = df["error"].fillna("").astype(str).str.strip()
    n_err = (~err.isin(["", "nan"])).sum()
    print(f"\n=== Progress: {runs_path.name} ===")
    print(f"Rows: {len(df)} | Queries: {df['query_id'].nunique()}/20 | Errors: {n_err}")
    print(df.groupby("query_id").size().sort_index().to_string())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--merge", type=Path, nargs="*", default=[])
    p.add_argument("--out-dir", type=Path, default=ROOT / "email_dataset_result" / "figures")
    p.add_argument("--tag", type=str, default="part2")
    args = p.parse_args()

    paths = list(args.merge) + [args.runs]
    if len(paths) == 1:
        runs_path = paths[0]
    else:
        from merge_ea_kvzip_email_runs import merge_runs

        merged = merge_runs(paths)
        runs_path = args.out_dir.parent / f"_merged_for_plot_{args.tag}.csv"
        merged.to_csv(runs_path, index=False)
        print(f"Merged {len(paths)} files -> {runs_path}")

    print_progress(runs_path)
    summary = summarize_runs(runs_path)
    sum_path = args.out_dir.parent / f"ea_kvzip_email_summary_{args.tag}.csv"
    summary.to_csv(sum_path, index=False)
    print(f"Wrote {sum_path} ({len(summary)} rows)")

    tag = args.tag
    model = "Qwen2.5-0.5B (email_dataset, no CPT)"
    filt_macro = macro_by_method(summary, "filter", "f1")
    ext_macro = macro_by_method(summary, "extract", "accuracy")

    plot_macro(
        filt_macro,
        "f1",
        "Mean F1",
        f"{model} — Filter tasks (mean F1 vs compression)",
        args.out_dir / f"email_{tag}_filter_mean_f1.png",
    )
    plot_macro(
        ext_macro,
        "accuracy",
        "Mean accuracy",
        f"{model} — Extract tasks (mean accuracy vs compression)",
        args.out_dir / f"email_{tag}_extract_mean_accuracy.png",
    )
    plot_macro(
        macro_by_method(summary, "filter", "recall"),
        "recall",
        "Mean recall",
        f"{model} — Filter mean recall",
        args.out_dir / f"email_{tag}_filter_mean_recall.png",
    )
    plot_per_query_f1(
        summary,
        args.out_dir / f"email_{tag}_filter_f1_per_query.png",
        f"{model} — Filter F1 per query",
    )


if __name__ == "__main__":
    main()
