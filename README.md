```markdown
# kv-cache-compression-benchmark

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![kvpress](https://img.shields.io/badge/built%20on-NVIDIA%20kvpress-76b900.svg)](https://github.com/NVIDIA/kvpress)

**Can you compress a document's KV cache once, reuse it across every query, and still get useful answers?**
Benchmarks three KV-cache compression methods across text and vision-language workloads: Expected Attention and KVzip, which are *query-agnostic* so the compressed cache can be reused, against Finch, which is *query-dependent*. The finding is that there is **no universal winner**. The best compressor changes with the dataset, the model, and even the query type.

---

## Problem statement

LLM-native data systems such as Palimpzest and Lotus expose *semantic operators* (`filter`, `extract`, `map`) over collections of documents. Each operator re-sends the same document through the model, so a corpus of 1,000 emails answered with 20 queries pays for 20,000 prefills of text that never changed. The obvious fix is to prefill each document once, keep its KV cache, and reuse it. Full caches are too large to keep, which makes cache *compression* the enabling step, but compression only enables reuse if it is **query-agnostic**: a cache pruned using the query cannot be shared by the next operator. This benchmark asks what that reusability actually costs in answer quality, by sweeping the compression ratio `r` (the fraction of KV pairs **removed**) from 0.0 to 0.8 over three datasets, four models, and two query types (filter and extraction), all through NVIDIA's [kvpress](https://github.com/NVIDIA/kvpress) library.

## Results

Headline numbers at the most aggressive setting, `r = 0.8` (80% of KV pairs evicted). "Best method" is the winner for that dataset × model cell; accuracy and macro F1 are means over that cell's query set.

| Dataset | Model | Best method | Type | Mean accuracy | Mean macro F1 |
|---|---|---|---|---|---|
| Movie reviews (1,000 Rotten Tomatoes critic reviews) | Llama-3.2-1B-Instruct | **KVzip** | query-agnostic | 0.603 | 0.279 |
| Movie reviews | Qwen2.5-0.5B-Instruct | **Expected Attention** | query-agnostic | 0.412 | 0.035 |
| Emails (1,000 Enron emails) | Llama-3.2-1B-Instruct | **KVzip** | query-agnostic | 0.450 | 0.179 |
| Emails | Qwen2.5-0.5B-Instruct | **Expected Attention** | query-agnostic | 0.371 | 0.273 |
| Artwork (63 paintings, VL) | LLaVA-Next-8B | **Finch** | query-dependent | 0.663 | 0.571 |
| Artwork | Qwen3-VL-2B | **Finch** | query-dependent | 0.594 | 0.484 |

Grid: `r ∈ {0.0, 0.2, 0.4, 0.6, 0.8}`, 10 filter + 10 extraction queries per dataset.

### Behaviour across the ratio sweep

Expected Attention on the Enron benchmark, per compression ratio (Qwen2.5-0.5B-Instruct, n = 10 queries per cell):

| `r` | Filter mean F1 | Extraction mean accuracy |
|---|---|---|
| 0.2 | 0.860 | 0.264 |
| 0.4 | 0.860 | 0.267 |
| 0.6 | 0.838 | 0.215 |
| 0.8 | 0.860 | 0.213 |

Filter F1 is statistically flat from `r = 0.2` to `r = 0.8` (paired Δ = +0.0006, p = 0.96), i.e. discarding 80% of the KV cache costs essentially nothing on the yes/no filter task. Extraction degrades mildly (Δ = −0.05, p = 0.06). **Read the filter F1 with care**: precision is exactly 1.0 in all 80 filter rows, so F1 collapses to a monotone function of recall (mean recall 0.769), and the 95% CI over 10 queries is wide, [0.780, 0.940]. Two extraction queries (`query_012`, `query_017`) score 0.00 at every ratio for both methods and drag the extraction mean down. Filter and extraction metrics are **disjoint by construction**, F1/precision/recall exist only for filter queries, accuracy only for extraction queries, so there is no single scalar that summarises "system accuracy", and this README deliberately does not quote one.

## Key findings

1. **No universal winner.** The best compressor is a function of dataset × model × query type. Nothing here supports a blanket "method X dominates" claim, and results transfer poorly even between two small text models on the same corpus.
2. **Query-agnostic wins on text; query-dependent wins on vision-language.** KVzip and Expected Attention take every text cell; Finch takes both artwork cells by a wide margin (macro F1 0.571 / 0.484 vs. the text cells' 0.035–0.279). Image tokens appear to carry far more query-specific redundancy, which the query-dependent method can exploit and the reusable ones cannot.
3. **Filter-style operators tolerate aggressive compression; extraction does not.** Binary predicates survive `r = 0.8` with no measurable loss, while span extraction degrades steadily. A practical system should choose `r` per operator type, not globally.
4. **Macro F1 and accuracy disagree sharply on skewed query sets.** Movie/Qwen at `r = 0.8` reaches 0.412 accuracy with 0.035 macro F1, near-total class collapse hidden by an accuracy-only view. Report both.
5. **Compression cost is not free at inference time, even though we don't optimise for it.** On the email benchmark, KVzip averages ~4.03 s/sample vs. ~2.94 s for Expected Attention (mean paired ratio 1.37×, sd 0.06, n = 80). This is a *scoring* cost paid when the cache is built; in the intended deployment the cache is built once offline, so latency is reported for transparency rather than treated as a headline metric.

## Notebook

[`notebooks/results_walkthrough.ipynb`](notebooks/results_walkthrough.ipynb) reproduces every
number quoted above from the committed summary CSV, with outputs and figures rendered inline,
readable on GitHub without cloning, and runnable on CPU in seconds (`pip install -r
requirements-test.txt`).

## Repository structure

```
kv-cache-compression-benchmark/
├── scripts/
│   ├── run_ea_kvzip_reviews1000.py          # runner: binary sentiment over reviews_1000.csv
│   │                                        # also defines apply_kvpress_patch()
│   ├── run_ea_kvzip_email.py                # runner: 20 fixed queries over email_dataset/
│   ├── run_ea_kvzip_reviews1000_llama32_1b.py  # thin preset wrapper around the reviews runner
│   ├── plot_ea_kvzip_email.py               # email metric engine (summarize_runs) + figures
│   ├── plot_ea_kvzip_reviews1000.py         # tables + figures from the reviews summary CSV
│   ├── merge_ea_kvzip_email_runs.py         # dedupe/merge multiple email checkpoints
│   └── summarize_ea_kvzip_runs.py           # legacy standalone summarizer (see Caveats)
├── reviews_1000.csv                         # not committed, see Data
├── email_dataset/                           # not committed, see Data
│   ├── emails_with_cpt.csv
│   ├── query_mapping.txt
│   └── ground_truth/query_000.csv … query_019.csv
├── reviews_ea_kvzip_output/                 # generated: runs + summary CSVs
└── email_dataset_result/                    # generated: runs + summary CSVs
```

`plot_ea_kvzip_email.py` is both the plotter and the email metric engine. `run_ea_kvzip_email.py` imports `summarize_runs` from it, so it is a hard runtime dependency of the email runner (and pulls in matplotlib). All scripts resolve paths from `ROOT = Path(__file__).resolve().parent.parent` and insert `ROOT` on `sys.path`, so they can be launched from any working directory.

**Scope of the committed code:** this harness implements the **Expected Attention and KVzip** arms on the two **text** datasets. The Finch and vision-language numbers in the results table come from the same study but a different runner and are reported here for completeness, not reproduced by these scripts.

## Setup

Requires Python ≥ 3.10 and, realistically, an NVIDIA GPU with CUDA. CPU execution works but is impractically slow for the full grid.

```bash
git clone https://github.com/<your-org>/kv-cache-compression-benchmark.git
cd kv-cache-compression-benchmark

python -m venv .venv && source .venv/bin/activate
pip install torch transformers accelerate pandas scikit-learn tqdm kvpress
```

Llama-3.2 is gated on the Hugging Face Hub, so authenticate before the first run:

```bash
huggingface-cli login
```

## Reproducing the benchmarks

Both runners take the model from `--model-id`; nothing is hardcoded. The experiment grid is fixed at `COMPRESSION_RATIOS = [0.2, 0.4, 0.6, 0.8]` with two configs, `ea_cpt_0` and `kvzip_cpt_0`.

**Movie reviews, full 1,000 reviews (8,000 inferences: 1000 × 2 methods × 4 ratios):**

```bash
python scripts/run_ea_kvzip_reviews1000.py \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --row-start 0 --row-end 1000
```

```bash
python scripts/run_ea_kvzip_reviews1000.py \
  --model-id meta-llama/Llama-3.2-1B-Instruct \
  --row-start 0 --row-end 1000
```

Note that `--row-start` defaults to `100` (it exists to resume rows 101–1000); pass `--row-start 0` explicitly for a run from scratch.

**Emails, all 20 queries (~16,000 inferences):**

```bash
python scripts/run_ea_kvzip_email.py --model-id Qwen/Qwen2.5-0.5B-Instruct
```

**A single email query, for a fast smoke test:**

```bash
python scripts/run_ea_kvzip_email.py \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --query-start 3 --query-end 4
```

**Rebuild metrics from existing runs without any inference:**

```bash
python scripts/run_ea_kvzip_reviews1000.py --summarize-only
python scripts/run_ea_kvzip_email.py --summarize-only
```

**Merge checkpoints from split sessions:**

```bash
python scripts/merge_ea_kvzip_email_runs.py \
  --inputs email_dataset_result/part1.csv email_dataset_result/part2.csv \
  --out email_dataset_result/email_ea_kvzip_runs.csv
```

Merge rule: for the same `(query_id, config, compression_ratio, email_id)`, the row **without** an error wins; if both succeeded, the row from the later input file wins.

**Figures:**

```bash
python scripts/plot_ea_kvzip_reviews1000.py \
  --summary reviews_ea_kvzip_output/reviews_ea_kvzip_summary.csv \
  --model "Qwen2.5-0.5B-Instruct"

python scripts/plot_ea_kvzip_email.py \
  --runs email_dataset_result/email_ea_kvzip_runs.csv \
  --tag local \
  --out-dir email_dataset_result/figures
```

Expect **hours** for a full sweep on a single GPU, and longer for the KVzip arms.

### Checkpointing and resume

Every finished inference is appended to a runs CSV as it completes, so a full sweep survives preemption, OOM, and Colab/Kaggle session limits.

| Behaviour | Rule |
|---|---|
| Resume | **On by default.** Re-run the identical command; completed cells are skipped. |
| "Done" | A row whose `error` column is empty. |
| Auto-retry | A row with a non-empty `error` (OOM, exception) is re-attempted on the next run. |
| `--no-resume` | Ignores the existing checkpoint. New rows still append to the same file. |
| `--import-runs PATH` | Seeds from another checkpoint when the target runs file does not yet exist. |
| `--summarize-only` | Recomputes the summary from runs; performs no inference. |

Checkpoint locations: `reviews_ea_kvzip_output/reviews_ea_kvzip_runs.csv` and `email_dataset_result/email_ea_kvzip_runs.csv`. **Do not delete a runs file while a run is in progress.** Per-row columns include `config`, `method`, `compression_ratio`, `gold`, `pred_label`, `latency_ms`, and `error`, so every aggregate in this README is re-derivable from the raw predictions.

## Data

**The datasets are not committed** (~58 MB, plus third-party licensing terms that are not ours to redistribute). Both runners expect the data at the repository root and will exit with a clear message if it is missing.

| Path | Contents | Source |
|---|---|---|
| `reviews_1000.csv` | 1,000 Rotten Tomatoes critic reviews with columns `reviewid`, `reviewtext`, `scoresentiment` | Rotten Tomatoes critic-review dumps distributed on Kaggle / HF Hub; sample 1,000 rows and rename columns to match |
| `email_dataset/emails_with_cpt.csv` | 1,000 Enron emails | The CMU Enron Email Dataset (`https://www.cs.cmu.edu/~enron/`), or its Hugging Face mirrors |
| `email_dataset/ground_truth/query_000.csv` … `query_019.csv` | Per-query gold labels: `yes` for filter queries, a gold answer string for extraction | Hand-annotated in this project; regenerate with your own annotations if you substitute a corpus |
| `email_dataset/query_mapping.txt` | The 20 query strings (indices 000–009 filter, 010–019 extraction) | This project |

Files must sit **directly** under `email_dataset/` with no extra nesting, or the runner raises `Dataset root must contain emails_with_cpt.csv`. Add `reviews_1000.csv`, `email_dataset/`, `reviews_ea_kvzip_output/`, and `email_dataset_result/` to `.gitignore`. The 63-painting artwork set used for the vision-language cells is likewise not redistributed here.

## Implementation notes

- **How compression is applied.** A fresh press is constructed per generation call with `compression_ratio` as its only argument and used as a context manager around `model.generate`, so hooks are registered and removed per sample and no press state leaks between samples. Every other press hyperparameter is left at kvpress defaults; the scripts implement no per-layer budget, no head budget, and no sink/window preservation of their own, eviction is entirely kvpress's logic.
- **kvpress compatibility shim.** `apply_kvpress_patch()` (in `run_ea_kvzip_reviews1000.py`, called before `from kvpress import ...` in both runners) rebinds `kvpress.utils.extract_keys_and_values`, `BasePress.forward_hook`, and `KVzipPress.forward_hook` to work with the newer transformers layered-`Cache` API (`cache.layers[i].keys/.values`) and with `QuantizedLayer`. The base hook carries a **prefill-only guard** (`if kwargs["cache_position"][-1] > q_len: return output`), so compression is applied during prefill and skipped during decode; the KVzip hook has no such guard and calls `score_kvzip` rather than `compress`.
- **Import-time dependency.** `run_ea_kvzip_reviews1000.py` imports `QuantizedLayer` from `transformers.cache_utils` at module scope, which means a transformers build without that symbol breaks **both** runners before argparse ever runs.

## Caveats and limitations

- **Small models only** (0.5B–8B). Nothing here says how these methods behave at 70B+, and compression tolerance is known to vary with scale.
- **Quality-focused, not latency-focused.** The premise is that caches are built once offline, so wall-clock is reported but never optimised for; no throughput or memory-footprint claim should be read into these results.
- **Small query sets.** Ten queries per task per dataset produce wide confidence intervals; treat individual cells as directional, and the cross-cell pattern (finding #1) as the durable result.
- **Metric asymmetry.** Filter and extraction metrics are disjoint (see Results); a filter precision pinned at exactly 1.0 across all rows is either a genuinely trivial precision task or a metric artifact, and is flagged rather than smoothed over.
- **Dead configuration path.** `use_cpt` is hardcoded `False`, so the only configs ever produced are `ea_cpt_0` and `kvzip_cpt_0`; the `cpt` column is populated in both datasets but never read, and the branch that would inject it into the prompt is unreachable.
- **Legacy script.** `scripts/summarize_ea_kvzip_runs.py` duplicates the reviews summarizer and its default paths do not match what the current runners write. Prefer `--summarize-only` on the runners.

## Citation

If this benchmark or its harness is useful to you, please cite the underlying methods:

```bibtex
@article{corallo2024finch,
  title   = {Finch: Prompt-guided Key-Value Cache Compression for Large Language Models},
  author  = {Corallo, Giulio and Papotti, Paolo},
  journal = {Transactions of the Association for Computational Linguistics (TACL)},
  year    = {2024}
}

@article{devoto2025expectedattention,
  title  = {Expected Attention: KV Cache Compression by Estimating Attention from Future Queries Distribution},
  author = {Devoto, Alessio and others},
  year   = {2025}
}

@article{kim2025kvzip,
  title  = {KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction},
  author = {Kim, Jang-Hyun and others},
  year   = {2025}
}

@inproceedings{palimpzest2025,
  title     = {Palimpzest: Optimizing AI-Powered Analytics with Declarative Query Processing},
  booktitle = {Conference on Innovative Data Systems Research (CIDR)},
  year      = {2025}
}

@article{patel2025lotus,
  title  = {Semantic Operators: A Declarative Model for Rich, AI-based Analytics Over Text Data},
  author = {Patel, Liana and others},
  year   = {2025}
}
```

Compression is executed through [NVIDIA kvpress](https://github.com/NVIDIA/kvpress); please cite that library as well.

## Acknowledgements

This benchmark comes out of the semester project *"Making LLMs Faster: Reusable Memory for Documents and Images"* (EURECOM, June 2026), by **Ahmed Chaoui Kouraichi** and **Huang Ruisi**. Huang Ruisi is a full co-author of the study: the vision-language track, the artwork dataset, and a large share of the evaluation runs behind these numbers are joint work.

## License

MIT, see [LICENSE](LICENSE). The datasets are **not** covered by this license and remain subject to the terms of their original sources.
```