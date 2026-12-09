from __future__ import annotations
from collections import defaultdict
from io import BytesIO
import pandas as pd
from .domain import allocate


def spending_ledger(transactions, receipts, links, include_unmatched=True):
    """A linked receipt replaces category detail, never adds another charge."""
    receipt_by_id = {r['id']:r for r in receipts}
    transaction_by_id = {t['id']:t for t in transactions}
    linked = {r['transaction_id']:r['receipt'] for r in links}
    matched_receipts = set(linked.values())
    rows = []
    for t in transactions:
        if t['status'] != 'active' or t['kind'] == 'transfer': continue
        base = {'date':t['date'], 'merchant':t['merchant'], 'currency':t['currency'], 'source':'Bank / manual', 'id':t['id']}
        if t['kind'] in ['expense','refund']:
            receipt = receipt_by_id.get(linked.get(t['id']))
            if receipt and t['kind'] == 'expense':
                for category, amount in allocate(-t['amount_cents'], receipt['items']):
                    rows.append(dict(base, category=category, spending_cents=amount, income_cents=0, source='Matched receipt'))
            else: rows.append(dict(base, category=t['category'], spending_cents=-t['amount_cents'], income_cents=0))
        elif t['kind'] == 'income': rows.append(dict(base, category=t['category'], spending_cents=0, income_cents=t['amount_cents']))
    if include_unmatched:
        for r in receipts:
            if r['id'] in matched_receipts: continue
            for category, amount in allocate(r['total_cents'], r['items']):
                rows.append({'date':r['date'],'merchant':r['vendor'],'currency':r['currency'],'source':'Unmatched receipt',
                             'id':r['id'],'category':category,'spending_cents':amount,'income_cents':0})
    return pd.DataFrame(rows, columns=['date','merchant','currency','source','id','category','spending_cents','income_cents'])


def recurring(transactions):
    groups = defaultdict(list)
    for t in transactions:
        if t['status'] == 'active' and t['kind'] == 'expense': groups[(t['merchant'], t['currency'])].append(t)
    rows = []
    for (merchant,currency), group in groups.items():
        dates = sorted({t['date'] for t in group})
        if len(dates) < 3: continue
        gaps = pd.Series(pd.to_datetime(dates)).diff().dt.days.dropna()
        amounts = pd.Series([-t['amount_cents']/100 for t in group])
        if 25 <= gaps.median() <= 35 and (amounts.max()-amounts.min()) <= max(2, amounts.median()*.15):
            rows.append({'Merchant':merchant,'Currency':currency,'Typical amount':round(amounts.median(),2),'Occurrences':len(group),'Last seen':dates[-1]})
    return pd.DataFrame(rows)


def export_transactions(transactions):
    rows = []
    for t in transactions:
        if t['status'] != 'active': continue
        rows.append({'date':t['date'],'description':t['description'],'merchant':t['merchant'],
                     'type':'Debit' if t['amount_cents'] < 0 else 'Credit','amount':t['amount_cents']/100,
                     'main_category':t['category'],'sub_category':t['subcategory'],'bank':t['bank'],'account':t['account']})
    return pd.DataFrame(rows, columns=['date','description','merchant','type','amount','main_category','sub_category','bank','account'])


def safe_spreadsheet(frame):
    frame = frame.copy()
    for col in frame:
        frame[col] = frame[col].map(lambda v: "'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@','\t','\r')) else v)
    return frame


def csv_bytes(frame): return safe_spreadsheet(frame).to_csv(index=False).encode('utf-8-sig')


def workbook_bytes(sheets):
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        for name, frame in sheets.items(): safe_spreadsheet(frame).to_excel(writer, sheet_name=name[:31], index=False)
    return output.getvalue()
