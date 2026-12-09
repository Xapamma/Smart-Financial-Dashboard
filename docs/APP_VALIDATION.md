# App validation

The integrated local app was checked with Python 3.12 and the pinned dependencies in `requirements.txt`.

| Check | Result |
| --- | --- |
| App and service tests (`python -m pytest -q`) | 21 passed |
| Existing benchmark unit tests | 5 passed |
| Streamlit server startup and loopback HTTP health endpoint | Passed; temporary server stopped after check |
| Receipt OCR on a generated image and scanned PDF | Passed with local Tesseract |
| CSV and XLSX parsing, dates, sign conventions, validation and overlapping imports | Passed |
| Login, retry lockout, account separation, encrypted persistence and missing-key handling | Passed |
| Receipt matching, cross-user rejection, linked-record edit guards and no double-counting | Passed |
| Exact-cent category allocation and refund/exclusion handling | Passed |
| Private correction memory, retailer/SKU product-name memory, and personal SGD training | Passed |
| Opt-in shared-rule approval and administrator authorization | Passed |
| CSV/XLSX formula escaping and workbook creation | Passed |
| Ollama/hosted JSON request contracts, remote consent and local-host restriction | Passed using mocked services |
| Streamlit demo, all nine pages, sign-out, real login, manual transaction, upload/reimport, receipt review/save, grid correction and budget/model actions | Passed via Streamlit AppTest |

The test environment emits one deprecation warning from its preinstalled AnyIO pytest plugin; the test results above pass. No real financial files were used in app tests. OCR fixtures, demo transactions, test credentials and test provider responses are invented.

The archived research scores were preserved; this app integration does not rerun the 60-fit benchmark or report new runtime-model accuracy. A local private model trained from a user's reviewed rows is distinct from those historical evaluations.

Live Ollama and paid-provider inference have not been exercised against a running model or real credentials. The Dockerfile and CI workflow are included; Docker was unavailable in the authoring environment, so no Docker image build is claimed here. GitHub Actions runs the automated checks after the commit when enabled. AppTest verifies Streamlit state and behavior; it does not replace a manual browser review on every operating system or an independent security audit. No online deployment was performed.
