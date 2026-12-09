# App sources and credits

## Savanna's prior projects

This unified app reimplements and combines workflows developed in:

- [Savanna McLelland — Bank-Statement-Processor](https://github.com/Xapamma/Bank-Statement-Processor), inspected at commit `d01ded849143e0490e7276fa6d72f2380e74f091`: multi-bank normalization, column mapping, merchant cleanup, and review of transfers/non-spending rows.
- [Savanna McLelland — Receipt-Processor](https://github.com/Xapamma/Receipt-Processor), inspected at commit `1fad0fe6960a63d0f9e0f5f774416494814478d0`: receipt OCR, structured line items/SKU, local-model-assisted extraction, SQLite persistence, receipt review, budgets and vendor/category/month analysis.
- [Savanna McLelland — Streamlit-Budget-Dashboard](https://github.com/Xapamma/Streamlit-Budget-Dashboard), inspected at commit `f6e7db791d88dcf7ad87e01a69422e526097039b`: import review, nine-column export, categories, exclusions, analytics and budgets.
- [Savanna McLelland & Jillian — Final-Project--J-S](https://github.com/Xapamma/Final-Project--J-S): transaction-categorization research and evaluation context. Its exact-description grouping and cross-person findings motivate careful review and separation of runtime personalization from research scores.

The app implementation in `app.py` and `finance/` is new integration work. It does not copy the old repositories' databases, uploaded documents, transaction exports, merchant caches, or fitted private models. The receipt workflow uses Tesseract rather than the earlier EasyOCR stack; the local text parser supplements optional LLM extraction. All demo records are invented for this application and are not research data.

## Dependencies and documentation

The app depends on [Streamlit](https://github.com/streamlit/streamlit) (Apache-2.0), [Plotly.py](https://github.com/plotly/plotly.py) (MIT), [pandas](https://github.com/pandas-dev/pandas) (BSD-3-Clause), [NumPy](https://github.com/numpy/numpy) (BSD-3-Clause), [scikit-learn](https://github.com/scikit-learn/scikit-learn) (BSD-3-Clause), [pypdf](https://github.com/py-pdf/pypdf) (BSD-3-Clause), [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) (Apache-2.0/BSD-3-Clause, with PDFium and bundled third-party notices), [pytesseract](https://github.com/madmaze/pytesseract) and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (Apache-2.0), [Pillow](https://github.com/python-pillow/Pillow) (MIT-CMU), [cryptography](https://github.com/pyca/cryptography) (Apache-2.0/BSD-3-Clause), [openpyxl](https://openpyxl.readthedocs.io/) (MIT), and [xlrd](https://github.com/python-excel/xlrd) (BSD). [pytest](https://github.com/pytest-dev/pytest) (MIT) is a development dependency. Their original notices and bundled dependency licenses remain applicable when redistributing packages or container images; these links are acknowledgments, not replacements for those notices.

Optional local AI uses [Ollama](https://github.com/ollama/ollama) and its [JSON chat API](https://docs.ollama.com/api/chat). Installed model weights have their own licenses and hardware requirements; choose a model appropriate for your intended use. No AI model weights are distributed with this application. Hosted-provider terms and charges apply only when configured and explicitly invoked.

Implementation references include the official [Streamlit data editor](https://docs.streamlit.io/develop/api-reference/data/st.data_editor), [AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest), and [Tesseract installation](https://tesseract-ocr.github.io/tessdoc/Installation.html) documentation.

## Research resources

Full dataset, model, software, paper, adaptation, provenance, and reuse credits for the archived experiments remain in [SOURCES_AND_CREDITS.md](../full_comparison/output/SOURCES_AND_CREDITS.md) and [references.bib](../full_comparison/output/references.bib). That includes DoDataThings, Mitul Shah, Robert Laramee / MoneyData, the MoneyVis authors, Sentence Transformers, Sentence-BERT, and MiniLM. The app's personal model does not imply new evaluation results for those resources.
