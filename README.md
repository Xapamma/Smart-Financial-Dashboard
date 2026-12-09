# Smart-Financial-Dashboard

Machine-learning evaluation resources for the financial dashboard project.

## Full combined-data comparison

Five methods were evaluated using the same personal transactions, existing synthetic data, and cleaned Mitul sample. The four evaluation setups test held-out descriptions, merchant families, later dates, and an external MoneyData account history. The completed benchmark includes 60 selected fits and 180 inner configuration scores.

- [Executive summary (PDF)](full_comparison/output/full_ml_comparison_executive_summary.pdf)
- [Full report (PDF)](full_comparison/output/full_ml_comparison_report.pdf)
- [Full report (Markdown)](full_comparison/output/full_ml_comparison_report.md)
- [Results table (CSV)](full_comparison/output/full_ml_comparison_scores.csv)
- [Source and reproduction instructions](full_comparison/README.md)
- [Sources, credits, and license notes](full_comparison/output/SOURCES_AND_CREDITS.md)

Each cell below shows **accuracy / macro F1**.

| Method | Descriptions | Merchant families | Later dates | External MoneyData |
| --- | --- | --- | --- | --- |
| TF-IDF KNN | 58.7% / .450 | 48.0% / .346 | 72.3% / .717 | 39.3% / .311 |
| Embedding KNN | 63.8% / .479 | 46.3% / .334 | 74.8% / .737 | 38.8% / .357 |
| Random forest | 50.9% / .274 | 45.7% / .196 | 70.3% / .652 | 40.7% / .278 |
| Neural network | 60.9% / .464 | 54.7% / .417 | 74.3% / .746 | 38.3% / .288 |
| SGD logistic | 65.3% / .550 | 58.1% / .433 | 75.7% / .750 | 68.0% / .469 |

![Combined-data comparison](full_comparison/output/full_ml_comparison.png)

SGD logistic leads this comparison overall. Performance varies by category: all five methods have zero external F1 for Savings & Investments, and SGD also has zero external F1 for Health & Wellness. One personal history and one external UK account history provide exploratory evidence; they do not establish population-wide performance. MoneyData was kept outside training and tuning but had been inspected previously.

The source was reconstructed after workspace maintenance. A fresh verification run reproduced all 20 reported method-by-test results at the original displayed precision. See the [restoration and verification note](full_comparison/output/RESTORATION_AND_VERIFICATION.md) and [validation summary](full_comparison/output/verification_summary.json).

## Resources and attribution

The study uses personal labels supplied by Savanna McLelland, DoDataThings synthetic transactions, Mitul Shah's categorization dataset, MoneyData / MoneyVis, and the frozen Sentence Transformers all-MiniLM-L6-v2 model. Dataset, research, software, license, and adaptation details are retained in [SOURCES_AND_CREDITS.md](full_comparison/output/SOURCES_AND_CREDITS.md), [references.bib](full_comparison/output/references.bib), and the [DejaVu font notices](full_comparison/output/DEJAVU_FONT_LICENSE.txt).

Private inputs, per-row predictions, fitted private models, and embedding caches are required locally for full reproduction and are excluded from version control.
