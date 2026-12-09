# Run the financial workspace

Use Python 3.12. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux, instead:
# source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit. Create a username and password, or choose **Explore demo** for an isolated, temporary workspace with invented data. The normal workspace is stored in `~/.smart-financial-dashboard`; set `FINANCE_DATA_DIR` to change it. The default server binds to loopback.

## Receipt OCR

Text PDFs and pasted receipt text work without system OCR. Images and scanned PDF pages need [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) installed and available on PATH. Linux: `sudo apt-get install tesseract-ocr tesseract-ocr-eng`. macOS: `brew install tesseract`. For Windows, follow the installation options in the Tesseract documentation and add the executable directory to PATH. The Docker image includes English OCR.

1. In **Receipts & items**, upload one receipt's PDF or image pages together, in order, or paste its text.
2. Extract text, then choose the local text parser or optional AI extraction.
3. Review vendor, date, currency, total, tax, tip, discount, printed item names, quantities, SKU, line totals, categories, and product names. Missing dates stay blank until supplied.
4. Check the reconciliation message and acknowledge your review before saving. A discrepancy can be retained after review; it remains recorded as `variance_cents`.
5. Saved retailer/SKU product names are reused only in your workspace. No retailer SKU database is assumed, and no product lookup service is contacted.

The conservative local parser is a starting point for simple receipts. Complex layouts, returns, coupons, OCR mistakes, and quantities may require manual edits. Enter item totals as nonnegative full-line values; use the discount field for receipt-level discounts. Negative-total return receipts currently require entering a refund transaction instead.

## Statements

Upload multiple CSV, XLSX, XLS, or PDF statements. Choose sheet/header settings, map date/description and amount or debit/credit columns, and select the sign convention. Supply the bank and account nickname. You can remember this format in your workspace. CSV amounts use US decimal formatting; choose day/month/year when appropriate.

PDF parsing looks for date-led lines and decimal amounts. Select whether the transaction amount comes first or last, and specify the year when dates omit it. A statement that crosses New Year may need date correction after import. Compare the extracted text with the preview; a bank CSV is preferable for unsupported PDF layouts. The app does not guarantee universal bank-PDF parsing or extract summary totals as transactions.

Invalid rows are listed before import. Explicitly choose whether to skip those rows. Possible transfers, card payments, round-ups, declines, and reversals are retained with exclusion reasons. Review them under **Transactions → Excluded** and restore as appropriate. No transfer heuristic is assumed to be perfect.

Overlapping imports are compared within the same bank, account nickname, and currency using normalized description, date, signed amount, and occurrence count. Two identical purchases in one export are retained; reimporting the same purchases does not add them again. Use consistent account nicknames across overlapping exports. Once saved, rows persist independently of the upload widget. Updating the transaction grid edits the saved record; re-uploading is not a replacement operation.

## Review and learning

**Transactions** supports search, edits, review flags, exclusion/restoration, and remembered corrections. Subcategories must belong to the selected category; add any custom categories/subcategories in **Settings & learning**. Amount sign must match the transaction type. Reviewed labels are yours to confirm; keyword and ML suggestions are not automatically trusted.

Personal correction memory matches normalized descriptions and cash-flow direction. The optional private model uses word/character TF-IDF and SGD logistic loss, trained in memory on at least 20 of your reviewed rows across at least two categories with two examples in each. It is a runtime personalization model with different training data/budgets from the archived benchmark. It has no newly measured accuracy claim and does not inherit that benchmark's scores. Its displayed scores are not calibrated confidence estimates. Train after signing in; transaction edits invalidate the session model. No fitted model is downloaded from an untrusted pickle.

Optional shared learning is scoped to the installation. Users explicitly submit merchant/category pairs; an administrator configured by `FINANCE_ADMIN_USER` approves them. Only opted-in users use approved, nonconflicting rules. Contributions omit bank descriptions, dates, amounts, accounts, and receipts. A user can withdraw their contributions. This is a working local shared-rule pool, not a public internet learning service.

## Matching and dashboard

**Matching** suggests exact-amount, same-currency charges within seven days, ranked by merchant similarity and date. You confirm the match; the app never silently links it. One receipt matches one bank transaction. Unlink before changing the charge amount/currency/type or excluding it.

The dashboard counts a matched purchase once, allocating its charge across receipt item categories. Tax, tips, discounts, and differences from OCR line totals are distributed proportionally, using integer cents so totals reconcile exactly. Unmatched receipts can be included or hidden. Refunds reduce net spending; transfers and excluded rows are omitted. Each currency has its own view. Monthly/YTD/custom views, merchant/category charts, possible recurring payments, and persistent monthly category budgets use this same ledger.

## Optional AI

For local Ollama:

```bash
ollama pull gemma3:4b
ollama serve
```

Set `OLLAMA_MODEL` to another installed model if desired. `OLLAMA_URL` is restricted to loopback. In Docker, the loopback service must run in the same network namespace; the standalone Docker app works without Ollama. Use the text parser/manual review when Ollama is not available.

A hosted or paid provider is optional. The host administrator can configure `FINANCE_REMOTE_AI_URL` (an HTTPS JSON chat-completions endpoint), `FINANCE_REMOTE_AI_MODEL`, and `FINANCE_REMOTE_AI_KEY`. Credentials come from environment variables. `.env.example` documents these names; Python does not load `.env` automatically. Each hosted request requires its own in-app consent to send the selected receipt text or transaction description, with possible provider charges. No automatic hosted fallback occurs. Provider output is reviewed before saving. Real provider calls need your own running service and credentials; the automated tests use a local mock of the JSON contract.

## Export and backup

**Exports** provides the original nine-column active-transaction CSV, receipt-item CSV, an XLSX workbook, and complete JSON records including exclusions. Choose one currency for CSV/workbook exports. Spreadsheet text cells are formula-escaped. JSON exports contain plaintext financial records and are not an automatic database-restore format.

For a restorable installation backup, stop the app and copy the entire data directory, including `workspace.sqlite3` and `encryption.key`, together. Keep the backup private. Losing the encryption key makes encrypted records unreadable; the app refuses to silently replace a missing key beside an existing database. Raw documents and OCR text are not persisted by app services; Streamlit holds uploads in memory during review and clears the app's upload widget after saving. Tesseract's Python wrapper uses automatically cleaned temporary image files while OCR runs. This is not a guarantee of forensic memory erasure.

## Docker and future hosting

```bash
docker build -t smart-finance .
docker run --rm -p 127.0.0.1:8501:8501 -v smart-finance-data:/data smart-finance
```

The image uses a nonroot account, persistent volume, health check, and OCR. It is prepared for local/container deployment; the Docker build itself requires Docker and package network access. Do not expose the local password implementation directly as a production consumer service. Before public hosting, add managed identity with account recovery/MFA, TLS/reverse-proxy controls, durable managed storage/backups, account lifecycle/deletion and operational monitoring, upload malware/isolation controls, external security review, and the necessary privacy/billing/legal flows. The local app has no email reset or payment subscriptions. Password retry limits, owner-scoped queries, encrypted record payloads, and Streamlit XSRF protection are implemented; these do not make a production security certification.

## Development checks

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m unittest discover -s full_comparison/source -p test_benchmark.py -v
```

Tests cover account isolation, login, encrypted persistence, import signs/dates/duplicates, receipt parsing/OCR, matching invariants, no double-counting, penny-exact allocation, exports, provider contracts, and Streamlit workflows. The benchmark and app dependencies are separate requirement sets: use `full_comparison/source/requirements.txt` to recreate the historical experiments.
