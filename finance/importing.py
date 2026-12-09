"""In-memory document extraction and reviewable statement normalization."""
from __future__ import annotations
from collections import Counter
from datetime import date
from io import BytesIO
import re
import zipfile
import pandas as pd
from PIL import Image, ImageOps
from pypdf import PdfReader
from .domain import cents, iso_date, clean_merchant

MAX_BYTES = 20 * 1024 * 1024
MAX_ROWS = 20_000
MAX_PAGES = 40
ALIASES = {
    'date': ['date', 'transaction date', 'posted date', 'posting date'],
    'description': ['description', 'original description', 'memo', 'details', 'name', 'payee'],
    'amount': ['amount', 'transaction amount', 'total'],
    'debit': ['debit', 'debits', 'withdrawal', 'withdrawals', 'debit amount'],
    'credit': ['credit', 'credits', 'deposit', 'deposits', 'credit amount'],
    'category': ['main category', 'category', 'main_category'],
    'subcategory': ['sub category', 'sub_category', 'subcategory'],
    'merchant': ['merchant', 'vendor', 'payee'],
    'bank': ['bank', 'institution'], 'account': ['account', 'account type'],
}


def validate_upload(data):
    if not data or len(data) > MAX_BYTES: raise ValueError('Choose a nonempty file no larger than 20 MB.')


def read_table(data, name, sheet=0, skiprows=0):
    validate_upload(data)
    ext = name.rsplit('.', 1)[-1].lower()
    if ext == 'csv':
        last = None
        for encoding in ['utf-8-sig', 'cp1252']:
            try:
                frame = pd.read_csv(BytesIO(data), encoding=encoding, sep=None, engine='python', skiprows=skiprows, nrows=MAX_ROWS + 1, dtype=str, keep_default_na=False)
                break
            except UnicodeDecodeError as exc: last = exc
        else: raise ValueError('Unable to read CSV encoding.') from last
    elif ext in ['xlsx', 'xls']:
        if ext == 'xlsx':
            with zipfile.ZipFile(BytesIO(data)) as z:
                if sum(i.file_size for i in z.infolist()) > 100 * 1024 * 1024:
                    raise ValueError('Expanded workbook is too large.')
        frame = pd.read_excel(BytesIO(data), sheet_name=sheet, skiprows=skiprows, nrows=MAX_ROWS + 1, dtype=str).fillna('')
    else: raise ValueError('Choose CSV, XLSX, or XLS.')
    if len(frame) > MAX_ROWS: raise ValueError('Split the export into files of at most 20,000 rows.')
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.columns.duplicated().any(): raise ValueError('Column headings must be unique.')
    return frame


def sheet_names(data, name):
    validate_upload(data)
    if not name.lower().endswith(('.xlsx', '.xls')): return []
    if name.lower().endswith('.xlsx'):
        with zipfile.ZipFile(BytesIO(data)) as z:
            if sum(i.file_size for i in z.infolist()) > 100 * 1024 * 1024: raise ValueError('Expanded workbook is too large.')
    with pd.ExcelFile(BytesIO(data)) as x: return x.sheet_names


def suggest_columns(columns):
    lookup = {str(c).lower().replace('_', ' '):c for c in columns}
    return {k:next((lookup[a.replace('_', ' ')] for a in aliases if a.replace('_', ' ') in lookup), '') for k, aliases in ALIASES.items()}


def ocr_image(image):
    import pytesseract
    if image.width * image.height > 25_000_000: raise ValueError('Image is larger than 25 megapixels.')
    image = ImageOps.exif_transpose(image).convert('RGB')
    try: return pytesseract.image_to_string(image, config='--psm 6', timeout=45)
    except pytesseract.TesseractNotFoundError as exc:
        raise ValueError('Install Tesseract OCR to read images and scanned PDFs, or paste their text below.') from exc


def extract_text(data, name, ocr=True):
    validate_upload(data)
    ext = name.rsplit('.', 1)[-1].lower()
    if ext == 'txt': return data.decode('utf-8-sig')[:200_000]
    if ext in ['jpg', 'jpeg', 'png']:
        with Image.open(BytesIO(data)) as image: return ocr_image(image)[:200_000]
    if ext != 'pdf': raise ValueError('Choose PDF, JPG, PNG, or TXT.')
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted: raise ValueError('Export an unlocked PDF first.')
    if len(reader.pages) > MAX_PAGES: raise ValueError('Split PDFs into at most 40 pages.')
    output = []
    pdf = None
    try:
        for number, page in enumerate(reader.pages):
            text = page.extract_text() or ''
            if len(text.strip()) < 20 and ocr:
                import pypdfium2 as pdfium
                if pdf is None: pdf = pdfium.PdfDocument(data)
                pdf_page = pdf[number]
                try:
                    w,h = pdf_page.get_size()
                    if w*h*4 > 25_000_000: raise ValueError('PDF page is too large to OCR safely.')
                    bitmap = pdf_page.render(scale=2)
                    try: text = ocr_image(bitmap.to_pil())
                    finally: bitmap.close()
                finally: pdf_page.close()
            output.append(text)
            if sum(map(len, output)) > 200_000: raise ValueError('Extracted text exceeds the 200,000-character limit.')
    finally:
        if pdf is not None: pdf.close()
    return '\n'.join(output)


def pdf_statement_table(text, year=None, amount_position='first'):
    """Conservative date-led lines. Unparsed lines remain visible in the UI."""
    year = year or date.today().year
    rows = []
    pattern = re.compile(r'^\s*(\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|\d{4}-\d{2}-\d{2})\s+(.+)$')
    money = re.compile(r'(?<!\w)(?:\(?-?\$?\d[\d,]*\.\d{2}\)?-?)(?:\s*(?:CR|DR))?(?!\w)', re.I)
    for line in text.splitlines():
        match = pattern.match(line)
        if not match: continue
        day, rest = match.groups()
        amounts = list(money.finditer(rest))
        if not amounts: continue
        chosen = amounts[0] if amount_position == 'first' else amounts[-1]
        description = rest[:amounts[0].start()].strip()
        if not description: continue
        if len(re.split('[/-]', day)) == 2: day = day.replace('-', '/') + '/' + str(year)
        rows.append({'Date': day, 'Description': description, 'Amount': chosen.group().strip()})
    return pd.DataFrame(rows, columns=['Date', 'Description', 'Amount'])


def normalize_rows(frame, mapping, *, positive_expenses=False, bank='', account='', currency='USD', dayfirst=False):
    result, errors = [], []
    if not mapping.get('date') or not mapping.get('description'): raise ValueError('Map a date and description column.')
    if not mapping.get('amount') and not (mapping.get('debit') or mapping.get('credit')):
        raise ValueError('Map an amount column, or debit and credit columns.')
    for idx, row in frame.iterrows():
        try:
            def cell(key): return str(row[mapping[key]]).strip() if mapping.get(key) else ''
            description = cell('description')
            if not description: raise ValueError('Description is blank.')
            if mapping.get('amount'):
                raw = cell('amount')
                amount = cents(raw)
                if positive_expenses: amount = -amount
            else:
                debit = abs(cents(cell('debit'))) if cell('debit') else 0
                credit = abs(cents(cell('credit'))) if cell('credit') else 0
                if debit and credit: raise ValueError('Both debit and credit contain money.')
                amount = credit - debit
            if not amount: raise ValueError('Zero amount: inspect this row.')
            kind = 'income' if amount > 0 else 'expense'
            status, reason = 'active', ''
            if re.search(r'\b(transfer|payment to.*card|credit card payment|keep the change|round.up)\b', description, re.I):
                kind, status, reason = 'transfer', 'excluded', 'Possible internal transfer or card payment'
            elif re.search(r'\b(declined|reversed|void)\b', description, re.I):
                status, reason = 'excluded', 'Possible declined, reversed, or void transaction'
            elif amount > 0 and re.search(r'\b(refund|return|reimbursement)\b', description, re.I): kind = 'refund'
            result.append({'date': iso_date(cell('date'), dayfirst), 'description': description,
                           'merchant': cell('merchant') or clean_merchant(description), 'amount_cents': amount,
                           'kind': kind, 'status': status, 'reason': reason, 'bank': cell('bank') or bank,
                           'account': cell('account') or account, 'currency': currency.upper(),
                           'category': cell('category') or ('Transfer' if kind == 'transfer' else 'Other'),
                           'subcategory': cell('subcategory'), 'reviewed': False, 'notes': '', 'source_row': int(idx) + 1})
        except (ValueError, KeyError) as exc: errors.append({'row': int(idx) + 1, 'error': str(exc)})
    return result, errors


def import_transactions(store, owner, rows, categories, source='Import'):
    from .domain import validate_transaction, normalize
    occurrence = Counter()
    validated = []
    for row in rows:
        r = validate_transaction(row, categories)
        identity = (r['date'], normalize(r['description']), r['amount_cents'], normalize(r['bank']), normalize(r['account']), r['currency'])
        occurrence[identity] += 1
        fp = store.fingerprint([*identity, occurrence[identity]])
        validated.append((dict(r, source=source), fp))
    inserted, skipped = 0, 0
    # Validation occurs for the full batch before any write.
    for row, fp in validated:
        _, created = store.put(owner, 'transaction', row, fp)
        inserted += int(created); skipped += int(not created)
    return inserted, skipped
