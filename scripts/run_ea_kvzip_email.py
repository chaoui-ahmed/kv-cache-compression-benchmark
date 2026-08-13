#!/usr/bin/env python3
"""Run EA/KVzip on email_dataset (query_000–019) with checkpoint resume.

Local GPU example:
  python scripts/run_ea_kvzip_email.py --model-id Qwen/Qwen2.5-0.5B-Instruct

Resume from query 9:
  python scripts/run_ea_kvzip_email.py --model-id <HF_ID> --query-start 9

Summarize only:
  python scripts/run_ea_kvzip_email.py --model-id <HF_ID> --summarize-only
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from run_ea_kvzip_reviews1000 import apply_kvpress_patch  # noqa: E402

COMPRESSION_RATIOS = [0.2, 0.4, 0.6, 0.8]
CONFIGS = [
    {"method": "ea", "use_cpt": False},
    {"method": "kvzip", "use_cpt": False},
]
FILTER_QUERY_IDS = set(range(10))
EXTRACT_QUERY_IDS = set(range(10, 20))
RUNS_FILENAME = "email_ea_kvzip_runs.csv"
SUMMARY_FILENAME = "email_ea_kvzip_summary.csv"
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


def parse_extract_pred(pred: str, gold: str) -> str:
    t = _norm(pred.split("Answer:")[-1] if "Answer:" in pred else pred)
    g = _norm(gold)
    if g and g in t:
        return g
    return t[:200]


def cfg_name(cfg: dict) -> str:
    return f"{cfg['method']}_cpt_{int(cfg['use_cpt'])}"


def resolve_dataset_root(path: Path) -> Path:
    if path.is_dir() and (path / "emails_with_cpt.csv").is_file():
        return path
    raise SystemExit(
        f"Dataset root must contain emails_with_cpt.csv directly: {path}\n"
        "Expected layout:\n"
        "  email_dataset/emails_with_cpt.csv\n"
        "  email_dataset/query_mapping.txt\n"
        "  email_dataset/ground_truth/query_XXX.csv"
    )


def load_query_mapping(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("query_"):
            continue
        qid, _, text = line.partition(":")
        out[qid.strip()] = text.strip()
    return out


def load_done(path: Path, resume: bool) -> set[tuple[str, ...]]:
    if not resume or not path.is_file():
        return set()
    ck = pd.read_csv(path)
    done: set[tuple[str, ...]] = set()
    for _, r in ck.iterrows():
        err = str(r.get("error", "")).strip().lower()
        if err in ("", "nan"):
            done.add(
                (
                    str(r["query_id"]),
                    str(r["config"]),
                    str(r["compression_ratio"]),
                    str(r["email_id"]),
                )
            )
    return done


def append_row(path: Path, row: dict) -> None:
    newfile = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CK_FIELDS, extrasaction="ignore")
        if newfile:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CK_FIELDS})
        f.flush()
        os.fsync(f.fileno())


def lookup_email_series(emails_df: pd.DataFrame, eid: int) -> pd.Series:
    if eid in emails_df.index:
        return emails_df.loc[eid]
    if 1 <= eid <= len(emails_df):
        return emails_df.iloc[eid - 1]
    raise KeyError(f"email id {eid} not in emails table (n={len(emails_df)})")


def email_text_for_row(gt_row: pd.Series, emails_df: pd.DataFrame) -> str:
    if "text" in gt_row.index and pd.notna(gt_row.get("text")) and str(gt_row["text"]).strip():
        return str(gt_row["text"]).strip()
    eid = int(gt_row["id"])
    return str(lookup_email_series(emails_df, eid)["text"]).strip()


def build_task_prompt(qnum: int, email_text: str, query_text: dict[str, str]) -> str:
    qkey = f"query_{qnum:03d}"
    task = query_text[qkey].replace("{email.text}", "the email above")
    nl = chr(10)
    if qnum in FILTER_QUERY_IDS:
        suffix = " Answer with one word: yes or no."
    else:
        suffix = " Answer briefly with only the requested value."
    return "Email:" + nl + email_text + nl + nl + "Task: " + task + suffix + nl + nl + "Answer:"


def summarize_email_runs(runs_path: Path, summary_path: Path) -> pd.DataFrame:
    from plot_ea_kvzip_email import summarize_runs

    summary = summarize_runs(runs_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-id",
        type=str,
        default=None,
        metavar="HF_MODEL",
        help="Hugging Face model id (required for inference, not for --summarize-only)",
    )
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=ROOT / "email_dataset",
        help="Email data dir (default: email_dataset/)",
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "email_dataset_result",
        help=f"Output dir for {RUNS_FILENAME} and {SUMMARY_FILENAME}",
    )
    p.add_argument("--query-start", type=int, default=0, help="First query index 0–19 (inclusive)")
    p.add_argument("--query-end", type=int, default=20, help="Exclusive end query index")
    p.add_argument("--row-slice-start", type=int, default=0, help="Row offset inside each GT CSV")
    p.add_argument("--row-slice-end", type=int, default=None, help="Exclusive row end per GT CSV")
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--import-runs", type=Path, default=None, help="Seed runs CSV before inference")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if not torch.cuda.is_available():
        print("Warning: CUDA not available; inference will be very slow on CPU.")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    runs_path = args.run_dir / RUNS_FILENAME
    summary_path = args.run_dir / SUMMARY_FILENAME

    if args.import_runs and args.import_runs.is_file() and not runs_path.is_file():
        import shutil

        shutil.copy2(args.import_runs, runs_path)
        print(f"Imported runs from {args.import_runs}")

    if args.summarize_only:
        if not runs_path.is_file():
            raise SystemExit(f"No runs file: {runs_path}")
        summary = summarize_email_runs(runs_path, summary_path)
        print(summary.to_string(index=False))
        print(f"\nWrote {summary_path}")
        return

    dataset_root = resolve_dataset_root(args.dataset_root)
    emails_path = dataset_root / "emails_with_cpt.csv"
    query_mapping_path = dataset_root / "query_mapping.txt"
    gt_dir = dataset_root / "ground_truth"
    if not gt_dir.is_dir():
        gt_dir = dataset_root

    for p in (emails_path, query_mapping_path):
        if not p.is_file():
            raise SystemExit(f"Missing required file: {p}")
    if not args.model_id:
        raise SystemExit("--model-id is required for inference (e.g. Qwen/Qwen2.5-0.5B-Instruct)")

    query_text = load_query_mapping(query_mapping_path)
    emails_df = pd.read_csv(emails_path, dtype=str).reset_index(drop=True)
    print(f"Dataset: {dataset_root}")
    print(f"Queries: {args.query_start}..{args.query_end - 1}; emails table: {len(emails_df)} rows")
    print(f"Checkpoint: {runs_path}")

    apply_kvpress_patch()
    from kvpress import ExpectedAttentionPress, KVzipPress

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print("Loading model:", args.model_id, "dtype:", dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=dtype, device_map="auto"
    )

    def run_generate(prompt: str, method: str, compression_ratio: float) -> str:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        gen_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
        }
        press_cls = ExpectedAttentionPress if method == "ea" else KVzipPress
        with torch.no_grad(), press_cls(compression_ratio=compression_ratio)(model):
            out = model.generate(**inputs, **gen_kwargs)
        return tokenizer.decode(out[0], skip_special_tokens=True)

    done = load_done(runs_path, resume=not args.no_resume)
    query_ids = list(range(args.query_start, args.query_end))

    for qnum in query_ids:
        qid = f"query_{qnum:03d}"
        gt_path = gt_dir / f"{qid}.csv"
        if not gt_path.is_file():
            print("Skip missing:", gt_path)
            continue
        qtype = "filter" if qnum in FILTER_QUERY_IDS else "extract"
        gt = pd.read_csv(gt_path, dtype=str)
        end = len(gt) if args.row_slice_end is None else min(int(args.row_slice_end), len(gt))
        gt = gt.iloc[int(args.row_slice_start) : end].reset_index(drop=True)
        print(f"\n=== {qid} ({qtype}) rows={len(gt)} ===")

        for cfg in CONFIGS:
            name = cfg_name(cfg)
            method = cfg["method"]
            use_cpt = bool(cfg["use_cpt"])
            for ratio in COMPRESSION_RATIOS:
                run_name = f"{qid}_{name}_r{ratio}"
                for _, row in tqdm(gt.iterrows(), total=len(gt), desc=run_name, leave=False):
                    email_id = str(int(row["id"]))
                    key = (qid, name, str(ratio), email_id)
                    if key in done:
                        continue
                    gold = "yes" if qtype == "filter" else _norm(row["answer"])
                    prompt = build_task_prompt(qnum, email_text_for_row(row, emails_df), query_text)
                    err, pred_raw, pred_label = "", "", ""
                    t0 = time.perf_counter()
                    try:
                        pred_raw = run_generate(prompt, method=method, compression_ratio=float(ratio))
                        tail = pred_raw.split("Answer:")[-1].strip()
                        if qtype == "filter":
                            pred_label = parse_yes_no(tail) or parse_yes_no(pred_raw) or ""
                        else:
                            pred_label = parse_extract_pred(tail or pred_raw, gold)
                    except Exception as e:
                        err = str(e)[:500]
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    try:
                        fname = str(lookup_email_series(emails_df, int(row["id"]))["filename"])
                    except Exception:
                        fname = email_id
                    append_row(
                        runs_path,
                        {
                            "query_id": qid,
                            "query_type": qtype,
                            "config": name,
                            "method": method,
                            "use_cpt": use_cpt,
                            "compression_ratio": ratio,
                            "email_id": email_id,
                            "filename": fname,
                            "gold": gold,
                            "pred_raw": pred_raw,
                            "pred_label": pred_label,
                            "latency_ms": latency_ms,
                            "error": err,
                        },
                    )
                    if not err:
                        done.add(key)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    summary = summarize_email_runs(runs_path, summary_path)
    print("\n=== Summary ===")
    print(summary.to_string(index=False))
    print(f"\nWrote {runs_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
