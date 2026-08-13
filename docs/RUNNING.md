# EA/KVzip Local GPU Evaluation (Movie + Email)

Both benchmarks use **EA** (`ExpectedAttentionPress`) and **KVzip** (`KVzipPress`) at compression ratios `0.2 · 0.4 · 0.6 · 0.8`. The model is set via `--model-id`, not hardcoded in the scripts.

| | **Movie reviews** | **Email** |
|--|-------------------|-----------|
| Script | `scripts/run_ea_kvzip_reviews1000.py` | `scripts/run_ea_kvzip_email.py` |
| Data | `reviews_1000.csv` (repo root) | `email_dataset/` |
| Task | Binary sentiment positive/negative | 20 queries (filter yes/no + extract) |
| Output dir | `reviews_ea_kvzip_output/` | `email_dataset_result/` |
| Runs file | `reviews_ea_kvzip_runs.csv` | `email_ea_kvzip_runs.csv` |
| Summary file | `reviews_ea_kvzip_summary.csv` | `email_ea_kvzip_summary.csv` |

**Do not mix data or CSVs between the two benchmarks.**

---

## 1. Environment (shared)

- **Python** ≥ 3.10
- **NVIDIA GPU** + CUDA (CPU works but is very slow)
- Disk space for model cache and result CSVs

```bash
cd kv-compression-benchmark

pip install torch transformers accelerate pandas scikit-learn tqdm kvpress
```

For gated models (e.g. Llama), log in to Hugging Face first:

```bash
huggingface-cli login
```

---

## 2. Checkpointing (shared)

Both scripts **resume by default**: each finished inference is **appended** to the runs CSV. After an interrupt, **re-run the same command**; completed cells are skipped automatically.

| Rule | Description |
|------|-------------|
| Treated as done | `error` column is empty |
| Retried automatically | `error` is non-empty (OOM, exception, etc.) |
| `--no-resume` | Ignore existing checkpoint (careful: new rows still append to the same file) |
| `--import-runs` | Seed from someone else's checkpoint when the target runs file does not exist yet |
| `--summarize-only` | No inference; rebuild summary from runs |

Do **not delete** the runs file while a run is in progress.

---

# I. Movie reviews (`reviews_1000`)

Entry: `scripts/run_ea_kvzip_reviews1000.py`  
Optional Llama preset: `scripts/run_ea_kvzip_reviews1000_llama32_1b.py`

## 1.1 Experiment

| Item | Description |
|------|-------------|
| Task | Binary sentiment on movie review text |
| Prompt | Review body + *Classify the movie review sentiment. Answer with one word only: positive or negative.* |
| Gold | `scoresentiment` → `positive` / `negative` |
| Scale | 1000 reviews × 2 methods × 4 ratios = **8000** inferences |
| Metrics | accuracy, macro F1, mean latency |

## 1.2 Data layout

Place `reviews_1000.csv` at the repo root (same level as `scripts/`):

```
kv-compression-benchmark/
├── reviews_1000.csv       # needs reviewtext, scoresentiment, reviewid, etc.
├── scripts/
│   ├── run_ea_kvzip_reviews1000.py
│   └── run_ea_kvzip_reviews1000_llama32_1b.py
└── …
```

`reviews_1000.csv` is usually in `.gitignore` and must be obtained separately.

## 1.3 Output files

| File | Role |
|------|------|
| `reviews_ea_kvzip_output/reviews_ea_kvzip_runs.csv` | Main checkpoint (per-review predictions) |
| `reviews_ea_kvzip_output/reviews_ea_kvzip_summary.csv` | Metrics aggregated by config × ratio |

## 1.4 Common flags

| Flag | Meaning |
|------|---------|
| `--model-id` | Hugging Face model id (required for inference) |
| `--row-start` / `--row-end` | Data slice (0-based, end exclusive) |
| `--dataset` | Custom CSV path (default `reviews_1000.csv`) |
| `--copy-summary-to-root` | Also write `ea_kvzip_summary.csv` at repo root (legacy name) |

**Note:** Default `--row-start 100` is for **resuming** rows 101–1000. For a **full** 1000-review run from scratch, use `--row-start 0`.

## 1.5 Commands

**Full 1000 reviews:**

```bash
python scripts/run_ea_kvzip_reviews1000.py \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --row-start 0 --row-end 1000
```

**Resume rows 100–999 (after a 0–99 checkpoint):**

```bash
python scripts/run_ea_kvzip_reviews1000.py \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --row-start 100 --row-end 1000
```

**Different model:**

```bash
python scripts/run_ea_kvzip_reviews1000.py \
  --model-id meta-llama/Llama-3.2-1B-Instruct \
  --row-start 0 --row-end 1000
```

**Llama backfill rows 0–99 (default output: `reviews_ea_kvzip_output_llama32_1b/`):**

```bash
python scripts/run_ea_kvzip_reviews1000_llama32_1b.py
```

**Continue from an existing runs file:**

```bash
cp path/to/their_runs.csv reviews_ea_kvzip_output/reviews_ea_kvzip_runs.csv

python scripts/run_ea_kvzip_reviews1000.py \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --row-start 0 --row-end 1000
```

**Re-summarize only:**

```bash
python scripts/run_ea_kvzip_reviews1000.py --summarize-only
```

**Plots (optional; summary needs n=1000 and use_cpt=False):**

```bash
python scripts/plot_ea_kvzip_reviews1000.py \
  --summary reviews_ea_kvzip_output/reviews_ea_kvzip_summary.csv \
  --model "Qwen2.5-0.5B-Instruct"
```

## 1.6 runs.csv columns

| Column | Meaning |
|--------|---------|
| `config` | e.g. `ea_cpt_0`, `kvzip_cpt_0` |
| `method` | `ea` or `kvzip` |
| `compression_ratio` | 0.2 / 0.4 / 0.6 / 0.8 |
| `row_id` | 0-based row index in the loaded slice |
| `reviewid` | Review id from the source CSV |
| `gold` | `positive` or `negative` |
| `pred_label` | Parsed prediction |
| `latency_ms` | Inference time (ms) |
| `error` | Empty = success; non-empty = failure (retried next run) |

## 1.7 Runtime and notes

- **KVzip** is much slower than **EA** (~1.7 s vs ~0.4 s per review on Qwen 0.5B, GPU-dependent). Full run often takes **several hours**.
- If you split work (0–99 and 100–999), merge into the **same** `reviews_ea_kvzip_runs.csv`, or run `--row-start 0 --row-end 1000` in one session.
- `Dataset not found: reviews_1000.csv`: place the CSV at the repo root.

---

# II. Email (`email_dataset`)

Entry: `scripts/run_ea_kvzip_email.py`

## 2.1 Experiment

| Item | Description |
|------|-------------|
| Task | Answer 20 fixed queries per email |
| Filter (query_000–009) | Yes/no whether the email matches a condition |
| Extract (query_010–019) | Short answer extraction/classification vs GT `answer` |
| Scale | ~20 queries × 100 emails/query × 2 × 4 ≈ **16,000** inferences (query_000 has 54) |
| Metrics | Filter: P/R/F1; Extract: accuracy; plus latency |

## 2.2 Data layout

Place `email_dataset` at the repo root. Files must sit **directly under `email_dataset/`** (no extra nested folder):

```
kv-compression-benchmark/
├── email_dataset/
│   ├── emails_with_cpt.csv
│   ├── query_mapping.txt
│   └── ground_truth/
│       ├── query_000.csv
│       └── …
│       └── query_019.csv
├── scripts/
│   └── run_ea_kvzip_email.py
└── …
```

The script reads `email_dataset/` by default. You usually **do not** need `--dataset-root`.

## 2.3 Output files

| File | Role |
|------|------|
| `email_dataset_result/email_ea_kvzip_runs.csv` | Main checkpoint |
| `email_dataset_result/email_ea_kvzip_summary.csv` | Metrics aggregated per query |

## 2.4 Common flags

| Flag | Meaning |
|------|---------|
| `--model-id` | Hugging Face model id (required for inference) |
| `--query-start` / `--query-end` | Query range (0–19, end exclusive) |
| `--row-slice-start` / `--row-slice-end` | Row slice within each GT CSV |
| `--import-runs` | Import someone else's checkpoint |

**Merge multiple runs files (e.g. split Kaggle sessions):**

```bash
python scripts/merge_ea_kvzip_email_runs.py \
  --inputs email_dataset_result/part1.csv email_dataset_result/part2.csv \
  --out email_dataset_result/email_ea_kvzip_runs.csv
```

Merge rule: for the same `(query_id, config, compression_ratio, email_id)`, prefer the row **without error**; if both succeed, keep the row from the **later** input file.

## 2.5 Commands

**Full 20 queries:**

```bash
python scripts/run_ea_kvzip_email.py --model-id Qwen/Qwen2.5-0.5B-Instruct
```

**Resume from query_009:**

```bash
python scripts/run_ea_kvzip_email.py --model-id Qwen/Qwen2.5-0.5B-Instruct --query-start 9
```

**Single query (debug):**

```bash
python scripts/run_ea_kvzip_email.py --model-id Qwen/Qwen2.5-0.5B-Instruct --query-start 3 --query-end 4
```

**Continue from an existing runs file:**

```bash
cp path/to/their_runs.csv email_dataset_result/email_ea_kvzip_runs.csv

python scripts/run_ea_kvzip_email.py --model-id Qwen/Qwen2.5-0.5B-Instruct
```

**Re-summarize only:**

```bash
python scripts/run_ea_kvzip_email.py --summarize-only
```

**Plots (optional):**

```bash
python scripts/plot_ea_kvzip_email.py \
  --runs email_dataset_result/email_ea_kvzip_runs.csv \
  --tag local \
  --out-dir email_dataset_result/figures
```

## 2.6 runs.csv columns

| Column | Meaning |
|--------|---------|
| `query_id` | e.g. `query_007` |
| `query_type` | `filter` or `extract` |
| `method` | `ea` or `kvzip` |
| `compression_ratio` | 0.2 / 0.4 / 0.6 / 0.8 |
| `email_id` | Email id |
| `gold` | `yes` for filter; GT answer for extract |
| `pred_label` | Parsed prediction |
| `latency_ms` | Inference time (ms) |
| `error` | Empty = success; non-empty = failure (retried next run) |

## 2.7 Runtime and notes

- **KVzip** is slower than **EA** (~3–4 s vs 2–3 s per email). Full run often takes **several hours to half a day**.
- `email_dataset/` and `email_dataset_result/` are large and usually gitignored.
- `Dataset root must contain emails_with_cpt.csv`: confirm data is in `email_dataset/` with **no extra nested directory**.

---

## 3. Quick start

```bash
# Movie — 1000 reviews
python scripts/run_ea_kvzip_reviews1000.py \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --row-start 0 --row-end 1000

# Email — 20 queries
python scripts/run_ea_kvzip_email.py --model-id Qwen/Qwen2.5-0.5B-Instruct
```
