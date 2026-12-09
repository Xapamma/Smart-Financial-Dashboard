# Restoration and verification

The saved December 8 report was recovered after scratch maintenance removed the unsaved source and exports. The PDFs preserve that report's headline table. The runner in source/benchmark.py is reconstructed from its documented protocol. Detailed CSV/JSON files and per-fold selections are from a fresh December 9 verification run, not recovered original per-fold artifacts.

All **20 headline accuracy/F1 cells reproduced at their originally reported precision** (accuracy to one percentage decimal, macro F1 to three decimals). This establishes agreement of the reported table, not byte-for-byte identity with the unavailable original runner. Original input hashes match the previously saved data audit.

The fresh run completed 60 selected fits and 180 inner configuration scores. Estimator warning messages: 0. Rare-class split warnings: 2. Maximum input token length: 41; inputs truncated at 128 tokens: 0.

The figures and PDF headline tables preserve the saved report's displayed precision. The main full_comparison_scores.csv contains full-precision scores from the new verification run. reference_report_scores.csv retains the recovered displayed values, and reported_result_reproduction.csv shows the comparison.

All five methods still have zero external F1 for Savings & Investments; SGD has zero external F1 for Health & Wellness. The external test is one UK account history with only compatible categories retained. The evidence does not establish population-wide performance.

This archive contains reports, charts, aggregate results, parameters, validation evidence, source, citations and license notices. Raw inputs, per-row private predictions, embeddings, fitted model binaries and pretrained caches are excluded. Reproduction instructions are in README.md.
