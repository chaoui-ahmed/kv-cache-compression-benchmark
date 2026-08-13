#!/usr/bin/env python3
"""Run EA/KVzip sentiment eval on reviews_1000.csv with checkpoint resume."""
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
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import QuantizedLayer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COMPRESSION_RATIOS = [0.2, 0.4, 0.6, 0.8]
CONFIGS = [
    {"method": "ea", "use_cpt": False},
    {"method": "kvzip", "use_cpt": False},
]
RUNS_FILENAME = "reviews_ea_kvzip_runs.csv"
SUMMARY_FILENAME = "reviews_ea_kvzip_summary.csv"
CK_FIELDS = [
    "config",
    "method",
    "use_cpt",
    "compression_ratio",
    "row_id",
    "reviewid",
    "gold",
    "pred_raw",
    "pred_label",
    "latency_ms",
    "error",
]


def apply_kvpress_patch() -> None:
    import kvpress.presses.base_press as _kv_base
    import kvpress.presses.kvzip_press as _kv_kz
    import kvpress.utils as _kv_utils

    def _extract_keys_and_values_fixed(cache, layer_idx: int):
        layer = cache.layers[layer_idx]
        if isinstance(layer, QuantizedLayer):
            return _kv_utils.dequantize_layer(layer)
        return layer.keys, layer.values

    def _forward_hook_fixed(self, module, input, kwargs, output):
        hidden_states = kwargs["hidden_states"]
        cache = kwargs["past_key_values"]
        cache_layer = cache.layers[module.layer_idx]
        q_len = hidden_states.shape[1]
        if kwargs["cache_position"][-1] > q_len:
            return output
        keys, values = _extract_keys_and_values_fixed(cache, module.layer_idx)
        keys, values = self.compress(module, hidden_states, keys, values, output[1], kwargs)
        if isinstance(cache_layer, QuantizedLayer):
            cache_layer._quantized_keys = cache_layer._quantize(keys, axis=cache_layer.axis_key)
            cache_layer._quantized_values = cache_layer._quantize(values, axis=cache_layer.axis_value)
            cache_layer.keys = torch.zeros(0, dtype=keys.dtype, device=keys.device)
            cache_layer.values = torch.zeros(0, dtype=keys.dtype, device=keys.device)
            cache_layer.cumulative_length = keys.shape[2]
        else:
            cache_layer.keys = keys
            cache_layer.values = values
        return output

    def _kvzip_forward_hook_fixed(self, module, input, kwargs, output):
        hidden_states = kwargs["hidden_states"]
        cache = kwargs.get("past_key_values", None) or kwargs.get("past_key_value", None)
        cache_layer = cache.layers[module.layer_idx]
        keys, values = _extract_keys_and_values_fixed(cache, module.layer_idx)
        keys, values = self.score_kvzip(module, hidden_states, keys, values, output[1], kwargs)
        if isinstance(cache_layer, QuantizedLayer):
            cache_layer._quantized_keys = cache_layer._quantize(keys, axis=cache_layer.axis_key)
            cache_layer._quantized_values = cache_layer._quantize(values, axis=cache_layer.axis_value)
            cache_layer.keys = torch.zeros(0, dtype=keys.dtype, device=keys.device)
            cache_layer.values = torch.zeros(0, dtype=keys.dtype, device=keys.device)
            cache_layer.cumulative_length = keys.shape[2]
        else:
            cache_layer.keys = keys
            cache_layer.values = values
        return output

    _kv_utils.extract_keys_and_values = _extract_keys_and_values_fixed
    _kv_base.BasePress.forward_hook = _forward_hook_fixed
    _kv_kz.KVzipPress.forward_hook = _kvzip_forward_hook_fixed


def normalize_label(s: str) -> str | None:
    t = str(s).strip().lower()
    if t in ("positive", "pos", "1", "true"):
        return "positive"
    if t in ("negative", "neg", "0", "false"):
        return "negative"
    return None


def parse_sentiment(pred_text: str) -> str | None:
    t = str(pred_text).strip().lower()
    if re.search(r"\bpositive\b", t):
        return "positive"
    if re.search(r"\bnegative\b", t):
        return "negative"
    if t.startswith("pos"):
        return "positive"
    if t.startswith("neg"):
        return "negative"
    return None


def cfg_name(cfg: dict) -> str:
    return f"{cfg['method']}_cpt_{int(cfg['use_cpt'])}"


def load_done(path: Path, resume: bool) -> set[tuple[str, str, str]]:
    if not resume or not path.is_file():
        return set()
    ck = pd.read_csv(path)
    done: set[tuple[str, str, str]] = set()
    for _, r in ck.iterrows():
        err = str(r.get("error", "")).strip().lower()
        if err in ("", "nan"):
            done.add((str(r["config"]), str(r["compression_ratio"]), str(r["row_id"])))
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


def load_dataset(path: Path, row_start: int, row_end: int | None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df["gold"] = df["scoresentiment"].apply(normalize_label)
    df = df[df["gold"].notna()].copy().reset_index(drop=True)
    df["row_id"] = df.index.astype(int)
    end = len(df) if row_end is None else min(row_end, len(df))
    df = df.iloc[row_start:end].reset_index(drop=True)
    return df


def summarize_runs(runs_path: Path, summary_path: Path) -> pd.DataFrame:
    runs = pd.read_csv(runs_path)
    runs["error"] = runs["error"].fillna("").astype(str).str.strip()
    ok = runs[(runs["error"] == "") | (runs["error"].str.lower() == "nan")].copy()
    ok = ok[ok["pred_label"].notna() & (ok["pred_label"].astype(str).str.len() > 0)]

    rows = []
    for cfg in sorted(ok["config"].unique()):
        for r in sorted(ok["compression_ratio"].unique(), key=float):
            part = ok[(ok["config"] == cfg) & (ok["compression_ratio"].astype(float) == float(r))]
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=ROOT / "reviews_1000.csv")
    p.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "reviews_ea_kvzip_output",
        help=f"Output dir for {RUNS_FILENAME} and {SUMMARY_FILENAME}",
    )
    p.add_argument(
        "--model-id",
        type=str,
        default=None,
        metavar="HF_MODEL",
        help="Hugging Face model id (required for inference, not for --summarize-only)",
    )
    p.add_argument("--row-start", type=int, default=100, help="0-based start index (default: 100 = rows 101-1000)")
    p.add_argument("--row-end", type=int, default=1000, help="exclusive end index")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--copy-summary-to-root", action="store_true")
    p.add_argument("--import-runs", type=Path, default=None, help="Merge prior runs CSV (e.g. first 100 from Colab)")
    return p


def main(argv: list[str] | None = None, args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = build_parser().parse_args(argv)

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
        summary = summarize_runs(runs_path, summary_path)
        print(summary.to_string(index=False))
        if args.copy_summary_to_root:
            summary.to_csv(ROOT / "ea_kvzip_summary.csv", index=False)
        return

    if not args.dataset.is_file():
        raise SystemExit(f"Dataset not found: {args.dataset}")
    if not args.model_id:
        raise SystemExit("--model-id is required for inference (e.g. Qwen/Qwen2.5-0.5B-Instruct)")

    apply_kvpress_patch()
    from kvpress import ExpectedAttentionPress, KVzipPress

    model_id = args.model_id
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print("Loading model:", model_id, "dtype:", dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map="auto")

    def run_generate(prompt: str, method: str, compression_ratio: float) -> str:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        gen_kwargs = {"max_new_tokens": args.max_new_tokens, "pad_token_id": tokenizer.pad_token_id}
        press_cls = ExpectedAttentionPress if method == "ea" else KVzipPress
        with torch.no_grad(), press_cls(compression_ratio=compression_ratio)(model):
            out = model.generate(**inputs, **gen_kwargs)
        return tokenizer.decode(out[0], skip_special_tokens=True)

    df = load_dataset(args.dataset, args.row_start, args.row_end)
    print(f"Dataset slice: row_id {args.row_start}..{args.row_end - 1} ({len(df)} reviews)")
    print(f"Runs checkpoint: {runs_path}")

    done = load_done(runs_path, resume=not args.no_resume)
    nl = chr(10)
    task_q = "Classify the movie review sentiment. Answer with one word only: positive or negative."

    for cfg in CONFIGS:
        name = cfg_name(cfg)
        method = cfg["method"]
        use_cpt = bool(cfg["use_cpt"])
        for ratio in COMPRESSION_RATIOS:
            run_name = f"{name}_r{ratio}"
            print("\nRunning:", run_name)
            for _, row in tqdm(df.iterrows(), total=len(df), desc=run_name, leave=False):
                row_id = str(int(row["row_id"]))
                key = (name, str(ratio), row_id)
                if key in done:
                    continue
                review = str(row["reviewtext"]).strip()
                head = "Review:" + nl + review + nl + nl + task_q
                if use_cpt:
                    cpt_cell = row.get("cpt") if "cpt" in row.index else None
                    if cpt_cell is not None and pd.notna(cpt_cell) and str(cpt_cell).strip():
                        body = head + nl + nl + "CPT:" + nl + str(cpt_cell).strip()
                    else:
                        body = head
                else:
                    body = head
                prompt = body + nl + nl + "Answer:"
                err, pred_raw, pred_label = "", "", ""
                t0 = time.perf_counter()
                try:
                    pred_raw = run_generate(prompt, method=method, compression_ratio=float(ratio))
                    tail = pred_raw.split("Answer:")[-1].strip()
                    pred_label = parse_sentiment(tail) or parse_sentiment(pred_raw) or ""
                except Exception as e:
                    err = str(e)[:500]
                latency_ms = (time.perf_counter() - t0) * 1000.0
                append_row(
                    runs_path,
                    {
                        "config": name,
                        "method": method,
                        "use_cpt": use_cpt,
                        "compression_ratio": ratio,
                        "row_id": row_id,
                        "reviewid": str(row["reviewid"]),
                        "gold": str(row["gold"]),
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

    summary = summarize_runs(runs_path, summary_path)
    print("\n=== Summary (this runs file) ===")
    print(summary.to_string(index=False))
    print(f"\nWrote {summary_path}")

    if args.copy_summary_to_root:
        root_summary = ROOT / "ea_kvzip_summary.csv"
        summary.to_csv(root_summary, index=False)
        print(f"Wrote {root_summary}")

    # Report coverage for full 1000-row grid
    if runs_path.is_file():
        ck = pd.read_csv(runs_path)
        ok = ck["error"].fillna("").astype(str).str.strip().isin(["", "nan"])
        n_ok = int(ok.sum())
        n_rows = ck["row_id"].nunique()
        print(f"\nCheckpoint: {n_ok} successful rows, {n_rows} unique row_id in runs file")
        expected = 1000 * len(CONFIGS) * len(COMPRESSION_RATIOS)
        print(f"Expected cells for full 1000×4×4 grid: {expected} (have {len(ck)} total lines)")


if __name__ == "__main__":
    main()
