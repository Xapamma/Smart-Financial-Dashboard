# Full combined-data ML comparison

The PDFs summarize the saved December 8 benchmark. The detailed CSV/JSON logs come from a December 9 verification run with reconstructed source. Scratch maintenance removed the original unsaved runner and per-fold files. They are not mislabeled here as recovered originals. `verification_summary.json` checks every headline cell at its originally displayed precision.

All five pipelines use the same personal history, existing synthetic rows, cleaned Mitul sample, outer splits and source-weighting policy. MoneyData is external to fitting and tuning. This is a bounded pipeline comparison, with three configurations and one inner holdout per outer job; representations and model-specific budgets vary. Read the full report for limitations and source credits.

## Input layout

From a parent working directory, arrange:

| Path | Input |
| --- | --- |
| `inputs/Financial dashboard business/savanna_transactions.csv` | Original 998-row personal export |
| `inputs/transactions-synthetic.csv` | DoDataThings 68,000-row CSV |
| `inputs/Financial dashboard business/0000.parquet` | Original Mitul parquet |
| `inputs/Financial dashboard business/Bank Transactions Dataset.zip` | MoneyData workbook archive |
| `inputs/Financial dashboard business/PRIVATE_bank_v3.joblib` | Prior project model, hashed for provenance only |
| `full_comparison/source/` | Source from this bundle |

Place `reference_report_scores.csv` and `recovered_dec8_report.md` in `full_comparison/output/`. Obtain original data from its creators/owner; inputs are not bundled. Check hashes in `data_audit.json` before calling a run an exact reproduction.

## Reproduce

Use Python 3.12 and the pinned requirements:

```bash
python -m pip install -r full_comparison/source/requirements.txt

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  python full_comparison/source/prepare.py --root /absolute/path/to/working-directory

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python full_comparison/source/benchmark.py \
  --root /absolute/path/to/working-directory/full_comparison --workers 2

python -m unittest discover -s full_comparison/source -p test_benchmark.py -v

python full_comparison/source/validate.py \
  --root /absolute/path/to/working-directory/full_comparison

python full_comparison/source/render.py \
  --root /absolute/path/to/working-directory/full_comparison
```

Preparation downloads pinned public MiniLM weights and performs local inference. It sends no transactions to a paid inference API. The encoder is frozen; TF-IDF and MLP scaling are fitted inside each training stage. The forest uses 80 trees and 20% bootstrap samples per tree; MLP has a 100-epoch cap and training-loss stopping. Source-weighted inverse-distance KNN gives exact matches precedence.

The old `run_dataset_comparison.py` is imported for data-audit helpers; `benchmark.py` is the five-method entry point. Resume requires identical benchmark source and prepared data/embedding bytes. Keep per-row pickle checkpoints, original private data, embeddings, fitted models and caches private; none is bundled here. All creator/research/software credits and adaptation notes are in `SOURCES_AND_CREDITS.md`, with bibliography and font notices retained.
