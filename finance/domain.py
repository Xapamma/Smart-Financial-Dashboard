from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
import unicodedata

CATEGORIES = {
    'Food & Dining': ['Groceries', 'Restaurants', 'Snacks'],
    'Shopping & Supplies': ['Household', 'Clothing', 'Electronics', 'Other'],
    'Housing & Bills': ['Rent / Mortgage', 'Utilities', 'Internet / Phone'],
    'Transportation': ['Fuel', 'Maintenance', 'Transit', 'Insurance'],
    'Health & Wellness': ['Medical', 'Pharmacy', 'Fitness', 'Personal Care'],
    'Education': ['Tuition', 'Books', 'Courses'],
    'Entertainment': ['Subscriptions', 'Activities', 'Media'],
    'Travel & Lodging': ['Flights', 'Lodging', 'Other'],
    'Gifts & Donations': ['Gifts', 'Donations'],
    'Family & Pets': ['Childcare', 'Baby', 'Pets'],
    'Savings & Investments': ['Savings', 'Investments'],
    'Fees & Interest': ['Fees', 'Interest'],
    'Income': ['Paycheck', 'Interest', 'Other'],
    'Transfer': ['Internal', 'Card Payment'],
    'Other': ['Uncategorized'],
}
KINDS = ['expense', 'income', 'refund', 'transfer']
STATUSES = ['active', 'excluded']


def normalize(value):
    value = unicodedata.normalize('NFKC', str(value)).casefold()
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', value)).strip()


def cents(value):
    """US-style money, using decimal arithmetic. Missing is never zero."""
    if value is None or str(value).strip().lower() in ('', 'nan', 'none', 'nat'):
        raise ValueError('An amount is required.')
    s = str(value).strip().replace(',', '').replace('$', '').replace('€', '').replace('£', '')
    negative = s.startswith('(') and s.endswith(')')
    s = s.strip('()').strip()
    if s.endswith('-'): negative, s = True, s[:-1]
    s = re.sub(r'\s*(CR|DR)$', '', s, flags=re.I)
    try:
        number = Decimal(s)
        if not number.is_finite() or abs(number) > 100_000_000:
            raise ValueError('Amount must be finite and under 100 million.')
        amount = int((number * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    except (InvalidOperation, TypeError) as exc:
        raise ValueError(f'Invalid amount: {value}') from exc
    return -abs(amount) if negative else amount


def iso_date(value, dayfirst=False):
    if isinstance(value, (date, datetime)): return value.strftime('%Y-%m-%d')
    s = str(value).strip()
    formats = ['%Y-%m-%d', '%Y-%m-%d %H:%M:%S', '%Y/%m/%d']
    formats += ['%d/%m/%Y', '%d-%m-%Y', '%d/%m/%y'] if dayfirst else ['%m/%d/%Y', '%m/%d/%y', '%m-%d-%Y']
    formats += ['%b %d, %Y', '%B %d, %Y']
    for fmt in formats:
        try: return datetime.strptime(s, fmt).date().isoformat()
        except ValueError: pass
    raise ValueError(f'Invalid date: {s}. Check the date order.')


def clean_merchant(description):
    text = re.sub(r'\b(?:POS|DEBIT|CREDIT|PURCHASE|WITHDRAWAL|CHECKCARD|CARD)\b', ' ', str(description), flags=re.I)
    text = re.sub(r'\b\d{4,}\b', '', text)
    text = re.sub(r'\s+', ' ', text).strip(' *#-')
    return text[:100].title() or str(description)[:100]


def validate_transaction(row, categories):
    r = dict(row)
    r['date'] = iso_date(r.get('date', ''))
    r['description'] = str(r.get('description', '')).strip()[:1000]
    if not r['description']: raise ValueError('Description is required.')
    r['amount_cents'] = int(r['amount_cents'])
    if not r['amount_cents'] or abs(r['amount_cents']) > 10_000_000_000:
        raise ValueError('Enter a non-zero amount under 100 million.')
    if r.get('kind') not in KINDS: raise ValueError('Unknown transaction type.')
    if r['kind'] == 'expense' and r['amount_cents'] > 0: raise ValueError('Expenses must be negative.')
    if r['kind'] in ['income', 'refund'] and r['amount_cents'] < 0: raise ValueError('Income and refunds must be positive.')
    if r.get('status') not in STATUSES: raise ValueError('Unknown status.')
    r['currency'] = str(r.get('currency', 'USD')).upper()
    if not re.fullmatch('[A-Z]{3}', r['currency']): raise ValueError('Use a three-letter currency code.')
    r['category'] = str(r.get('category', 'Other'))
    if r['category'] not in categories: raise ValueError('Choose an existing category.')
    r['subcategory'] = str(r.get('subcategory', '')).strip()
    if r['subcategory'] and r['subcategory'] not in categories[r['category']]:
        raise ValueError('Subcategory does not belong to the selected category.')
    for field in ['merchant', 'bank', 'account', 'notes']:
        r[field] = str(r.get(field, '')).strip()[:1000]
    return r


def validate_receipt(receipt, categories):
    r = dict(receipt)
    r['date'] = iso_date(r.get('date', ''))
    r['vendor'] = str(r.get('vendor', '')).strip()[:200]
    if not r['vendor']: raise ValueError('A receipt vendor is required.')
    r['currency'] = str(r.get('currency', 'USD')).upper()
    if not re.fullmatch('[A-Z]{3}', r['currency']): raise ValueError('Use a three-letter currency code.')
    for key in ['total_cents', 'tax_cents', 'tip_cents', 'discount_cents']:
        r[key] = int(r.get(key, 0))
        if not 0 <= r[key] <= 10_000_000_000: raise ValueError('Receipt totals must be nonnegative and under 100 million.')
    if not r['total_cents']: raise ValueError('Receipt total must be positive.')
    items = []
    for item in r.get('items', []):
        if not str(item.get('name', '')).strip(): continue
        i = dict(item)
        i['name'] = str(i['name']).strip()[:300]
        i['product_name'] = str(i.get('product_name', '')).strip()[:300]
        i['sku'] = str(i.get('sku', '')).strip()[:100]
        i['quantity'] = float(i.get('quantity', 1))
        if not 0 < i['quantity'] <= 1_000_000: raise ValueError('Item quantity must be positive.')
        i['line_cents'] = int(i['line_cents'])
        if not 0 <= i['line_cents'] <= 10_000_000_000: raise ValueError('Use nonnegative item totals; enter discounts in the discount field.')
        i['category'] = str(i.get('category', 'Other'))
        if i['category'] not in categories: raise ValueError('An item category is unknown.')
        items.append(i)
    if not items: raise ValueError('Add at least one receipt item.')
    r['items'] = items
    r['variance_cents'] = r['total_cents'] - (sum(i['line_cents'] for i in items) + r['tax_cents'] + r['tip_cents'] - r['discount_cents'])
    return r


def allocate(total, items):
    """Allocate the charged total, including tax/discounts, without losing cents."""
    weights = [max(0, int(i['line_cents'])) for i in items]
    denom = sum(weights)
    if not denom: return [('Other', total)]
    floors = [(total * w) // denom for w in weights]
    remaining = total - sum(floors)
    order = sorted(range(len(items)), key=lambda i: (total * weights[i]) % denom, reverse=True)
    for i in order[:remaining]: floors[i] += 1
    return [(item['category'], amount) for item, amount in zip(items, floors)]
