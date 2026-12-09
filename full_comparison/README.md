# Combined-data benchmark

## Read the results

- [Executive summary](output/full_ml_comparison_executive_summary.pdf)
- [Detailed report](output/full_ml_comparison_report.md) and [PDF](output/full_ml_comparison_report.pdf)
- [Five-method comparison table](output/full_ml_comparison_scores.csv)
- [Category scores](output/per_category_scores.csv), [confusion counts](output/confusion_counts.csv), and [tuning scores](output/tuning_scores.csv)
- [Verification evidence](output/verification_summary.json) and [restoration note](output/RESTORATION_AND_VERIFICATION.md)
- [Credits and reuse notes](output/SOURCES_AND_CREDITS.md)

The source lives in `source/`; saved aggregate results, charts, reports, parameters, and provenance metadata live in `output/`. The original verification and validation logs are retained alongside this README.

## Reproduce from the repository

Use Python 3.12. Follow the input layout and commands in the [source README](source/README.md), treating this repository root as the working directory. The required reference table and recovered report are already in `output/`. Install the pinned benchmark dependencies in a virtual environment:

```bash
python -m venv .venv
# Activate .venv for your operating system before continuing.
python -m pip install -r full_comparison/source/requirements.txt
python -m unittest discover -s full_comparison/source -p test_benchmark.py -v
```

Full fitting requires the original local inputs listed in the source README. Preparation downloads the pinned public encoder weights and performs local inference. Model binaries, raw transactions, and caches belong in the ignored local directories.

`output/package_manifest.json` records the original downloadable archive layout: unprefixed result files now live under `output/`, `source/...` files still live under `source/`, the original archive README is preserved as `source/README.md`, and the two run logs live here. `repository_manifest.json` records the integrated repository paths and SHA-256 hashes.

The original benchmark scripts and saved result bytes are preserved. The historical verification summary records the completed run; running the full benchmark again requires its data, compute, and pinned environment.
