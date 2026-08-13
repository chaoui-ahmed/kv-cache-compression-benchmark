#!/usr/bin/env python3
"""EA/KVzip on reviews_1000 with Llama-3.2-1B-Instruct (no CPT).

Default slice: row_id 0–99 (backfill into an existing checkpoint that has 100–999).
Uses the same ea_kvzip_runs.csv as eval_ea_kvzip_reviews1000_llama32_1b.ipynb.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import run_ea_kvzip_reviews1000 as _base  # noqa: E402

DEFAULT_RUN_DIR = _base.ROOT / "reviews_ea_kvzip_output_llama32_1b"
LLAMA_MODEL = "meta-llama/Llama-3.2-1B-Instruct"


def build_llama_parser():
    p = _base.build_parser()
    # --model-id remains overridable; default preset for Llama backfill only.
    for action in p._actions:
        if action.dest == "model_id":
            action.required = False
            action.default = LLAMA_MODEL
            break
    p.set_defaults(
        run_dir=DEFAULT_RUN_DIR,
        row_start=0,
        row_end=100,
    )
    return p


if __name__ == "__main__":
    _base.main(args=build_llama_parser().parse_args())
