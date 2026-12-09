**December 8, 2026 — Financial dashboard business.** All five methods were trained and tuned using the same combined personal and synthetic sources. SGD logistic regression led both accuracy and macro F1 across all four tests under this benchmark’s search budget.

# Results

Each cell shows **accuracy / macro F1**. Macro F1 gives equal weight to each observed true category. Compare methods within a test column; different tests have different category support.

| ML method | Descriptions | Merchant families | Later dates | MoneyData |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF KNN | 58.7% / 0.450 | 48.0% / 0.346 | 72.3% / 0.717 | 39.3% / 0.311 |
| Embedding KNN | 63.8% / 0.479 | 46.3% / 0.334 | 74.8% / 0.737 | 38.8% / 0.357 |
| Random forest | 50.9% / 0.274 | 45.7% / 0.196 | 70.3% / 0.652 | 40.7% / 0.278 |
| Neural network | 60.9% / 0.464 | 54.7% / 0.417 | 74.3% / 0.746 | 38.3% / 0.288 |
| SGD logistic regression | 65.3% / 0.550 | 58.1% / 0.433 | 75.7% / 0.750 | 68.0% / 0.469 |

The description-grouped and merchant-family evaluations each pool 998 out-of-fold personal predictions across 13 target categories. The later-date holdout contains 202 rows and 12 categories. MoneyData contains 4,046 mapped external transactions and eight categories; none of its labels enters training or parameter selection.

# Material category failures

**All five methods scored zero F1 for Savings & Investments on MoneyData (151 rows).** The leading SGD method also scored zero F1 for Health & Wellness (27 rows). Aggregate leadership therefore does not establish dependable performance for every category. On this one UK history, SGD reached 68.0% accuracy and 0.469 macro F1.

# Combined training data

| Source | Available rows before holdout filtering | Role |
| --- | ---: | --- |
| Savanna’s labeled personal history | 998 | Personal training portions and held-out personal evaluation |
| DoDataThings v2 synthetic data | 64,000 mapped from 68,000 | Existing training supplement |
| Mitul Shah cleaned USA sample | 30,000 | Additional training supplement |
| MoneyData | 4,046 mapped from 6,567 | External evaluation only |

The fixed Mitul sample contains 5,000 normalized-deduplicated descriptions from each of six compatible original categories. The uploaded source has 4,501,043 rows, including 2,940,825 exact duplicate rows (65.3%). We retained the preceding experiment’s sample and mappings rather than changing them after seeing new outcomes.

Mitul categories retained: Food & Dining, Shopping & Retail, Entertainment & Recreation, Healthcare & Medical, Utilities & Services, and Charity & Donations. Mixed Financial Services, Government & Legal, Income, and Transportation categories were excluded because their definitions cross target-category boundaries. The source provides neither amount nor debit/credit direction; an empty direction prefix is used.

MoneyData exclusions remove incompatible labels and directions, savings/internal movements, cash withdrawals, ambiguous individual services, mixed insurance, and other uncertain mappings. The evaluated subset covers 61.6% of supplied rows. Repeated transactions are retained. Its Travel category maps to the target’s Travel & Lodging, whose personal definition includes airfare and travel/commute.

# Methods and tuning

| Pipeline | Representation | Three candidate configurations |
| --- | --- | --- |
| TF-IDF KNN | Word + character TF-IDF, cosine neighbors | k = 3, 7, 15 |
| Embedding KNN | Frozen 384-dimensional MiniLM, cosine neighbors | k = 3, 7, 15 |
| Random forest | Frozen MiniLM vectors | Max depth / minimum leaf: 12 / 3; 24 / 3; 16 / 8 |
| Neural network | Train-standardized frozen MiniLM vectors, MLP | Hidden units / alpha: 64 / 0.001; 128 / 0.001; 64 / 0.01 |
| SGD logistic regression | Same TF-IDF representation as lexical KNN | Alpha = 0.00001, 0.00003, 0.0001 |

TF-IDF uses word 1–2 grams (up to 40,000 features) and character 3–5 grams (up to 60,000), minimum document frequency 2, sublinear term frequency, and float32 matrices. Description normalization and debit/credit prefixes follow V3. Amount, bank, and account are not predictors.

Frozen model: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Local float32 ONNX inference uses attention-masked mean pooling and L2 normalization. All 58,335 unique normalized inputs were encoded without fitting the encoder or tokenizer. The observed maximum was 41 tokens, so the 128-token cap truncated none.

Total source weights are personal = 1, existing synthetic = 0.5, and Mitul = 0.5, normalized to mean row weight 1. SGD, forest, and MLP use sample weights. KNN uses those row weights in inverse-cosine-distance voting, with exact matches voting alone. Neighbor selection itself remains distance-based; identical weighting policies need not produce identical influence across algorithms.

The forest has 80 trees, square-root feature subsampling, and 20% bootstrap sampling per tree. SGD uses averaged logistic loss, a 200-epoch cap, and tolerance 0.001. MLP uses Adam, batch size 512, learning rate 0.001, a 100-epoch cap, and training-loss stopping with tolerance 0.001/patience 10; internal random validation is disabled. Estimator seed is 42.

# Evaluation design

Every method uses the same five seed-42 description-grouped folds and five merchant-family folds. Inside each outer training set, the first seed-314 five-way merchant-family split supplies one inner validation holdout. The chronological job instead uses the latest roughly 20% of its outer training dates for inner validation. The external job tunes using an inner split of the full personal history.

Each candidate’s TF-IDF and MLP scaling are fitted using only that inner training stage. Supplemental rows matching inner validation descriptions or merchant families are removed. The highest inner macro F1 wins, with ties resolved by grid order; the selected setting is refitted on permitted full outer training data and then evaluated on the outer test. Outer-description matches are filtered from sources, and outer merchant-family tests filter matching source families too.

**60 selected outer models and 180 inner configuration scores were completed.** KNN reuses its neighbor computation across its three k choices. This is a bounded nested-holdout search, with one inner holdout per outer job, rather than exhaustive hyperparameter optimization.

The later-date cutoff is October 28, 2025: 796 earlier rows for training and 202 on or after that date for testing; whole dates stay together. Supplemental corpora are fixed current resources, so this is not a historical simulation of available training data. Personal merchant-memory overrides were evaluated separately and disabled for MoneyData; the main table reports pure ML.

# Validation and limits

Checks passed for complete five-method/twelve-job coverage, identical training/test/source sizes within each job, candidate selection from training-only validation scores, aggregate/class/confusion arithmetic, identical personal outer splits to the preceding dataset experiment, source-isolation and date-order invariants, frozen embedding shape/unit norms, and code/data/embedding fingerprints. Five targeted weighted-KNN/source-isolation unit tests passed.

There were **zero estimator warnings** across the 180 candidate scores and 60 selected fits. Two rare-class split warnings occurred because an outer training set’s least common class had only three examples for a five-way inner split. Grouping can leave rare categories absent from inner validation, making selection unstable. Passing arithmetic checks does not establish population-wide accuracy.

MoneyData was already examined in the previous experiment. It remains external to fitting and tuning here, but is not a newly blinded research holdout. One personal training history plus one external UK history cannot establish generalization across households, banks, or countries. Manual category definitions, replaced personal names, dependent repeated transactions, imperfect merchant aliases, source weights, model representations, and bounded search budgets all affect these results.

The earlier 74.7% accuracy / 0.645 macro F1 personal result used personal + existing synthetic data with merchant memory. This benchmark uses both synthetic sources, train-only tuning, and separate raw-ML scoring; the SGD iteration cap also differs. The earlier results remain valid for their documented recipe. Small inner validation sets do not guarantee tuning will improve outer-test scores.

# Sources and credits

**MoneyData:** Robert Laramee (2026), *Bank Transactions Dataset*, Mendeley Data V1, [doi:10.17632/dnxtg6n4rv.1](https://doi.org/10.17632/dnxtg6n4rv.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). **MoneyVis:** Elif E. Firat, Dharmateja Vytla, Navya Vasudeva Singh, Zhuoqun Jiang, and Robert S. Laramee (2023), *MoneyVis: Open Bank Transaction Data for Visualization and Beyond*, EuroVis Short Papers, [doi:10.2312/evs.20231052](https://doi.org/10.2312/evs.20231052). Our adaptations comprise direction normalization, category mapping, and documented exclusions; no endorsement is implied.

**Synthetic datasets:** [DoDataThings — US Bank Transaction Categories v2](https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories-v2), listed as MIT, and [Mitul Shah — Financial Transaction Categorization Dataset](https://huggingface.co/datasets/mitulshah/transaction-categorization), listed as MIT. Our adaptations comprise mapping, holdout filtering, and the documented Mitul USA deduplication/sample. Mitul’s claimed externally sourced real-data component does not have a fully audited upstream provenance chain here.

**Model and research:** [Sentence Transformers community — all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), listed as Apache 2.0, frozen at the revision above. Underlying methods: Nils Reimers and Iryna Gurevych (2019), [Sentence-BERT](https://arxiv.org/abs/1908.10084), and Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang, and Ming Zhou (2020), [MiniLM](https://arxiv.org/abs/2002.10957). These weights and underlying methods are borrowed resources, not this project’s original research.

**Personal data and prior implementation:** Savanna McLelland supplied personal transactions and labels. Prior V3 project helpers supply TF-IDF construction, normalization, merchant grouping, and history rules. New work implements the combined-data five-method benchmark, source-weighted neighbor voting, nested parameter selection, validation, tables, and visual comparisons.

**Software:** Python 3.12; scikit-learn 1.8.0; NumPy 2.3.5; pandas 2.2.3; SciPy 1.17.0; joblib 1.5.3; Apache Arrow 26.0.1; openpyxl 3.1.5; Matplotlib 3.10.8; ONNX Runtime 1.32.0; Hugging Face Tokenizers 0.23.3; ReportLab 4.4.9; pypdf 6.21.4; and DejaVu Fonts. Original project/license links: [scikit-learn](https://github.com/scikit-learn/scikit-learn), [NumPy](https://github.com/numpy/numpy), [pandas](https://github.com/pandas-dev/pandas), [SciPy](https://github.com/scipy/scipy), [joblib](https://github.com/joblib/joblib), [Arrow](https://github.com/apache/arrow), [openpyxl](https://openpyxl.readthedocs.io/), [Matplotlib](https://github.com/matplotlib/matplotlib), [ONNX Runtime](https://github.com/microsoft/onnxruntime), [Tokenizers](https://github.com/huggingface/tokenizers), [ReportLab](https://www.reportlab.com/opensource/), [pypdf](https://github.com/py-pdf/pypdf), and [DejaVu Fonts](https://dejavu-fonts.github.io/).
