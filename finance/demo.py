"""Invented demonstration records; no personal transactions."""
from .importing import import_transactions
from .domain import CATEGORIES


def load_demo(store, owner):
    rows = []
    for month in ['2026-10', '2026-11', '2026-12']:
        for day, name, amount, category in [
            ('01','Example Payroll',320000,'Income'), ('02','Example Apartments',-120000,'Housing & Bills'),
            ('03','Example Grocery',-8432,'Food & Dining'), ('04','Example Transit',-3500,'Transportation'),
            ('05','Example Streaming',-1599,'Entertainment'), ('06','Example Pharmacy',-2400,'Health & Wellness'),
            ('07','Example Cafe',-1850,'Food & Dining'), ('08','Example Bookshop',-3200,'Shopping & Supplies')]:
            rows.append({'date':month+'-'+day,'description':name,'merchant':name,'amount_cents':amount,
                'category':category,'subcategory':'','kind':'income' if amount>0 else 'expense','status':'active',
                'bank':'Demo Bank','account':'Checking','currency':'USD','reviewed':True,'notes':''})
    import_transactions(store,owner,rows,CATEGORIES,'Invented demo')
    receipt={'vendor':'Example Grocery','date':'2026-12-03','currency':'USD','total_cents':8432,'tax_cents':232,
        'tip_cents':0,'discount_cents':0,'variance_cents':0,'items':[
        {'name':'Weekly groceries','sku':'123456789','product_name':'Weekly groceries','quantity':1,'line_cents':6200,'category':'Food & Dining'},
        {'name':'Cleaning supplies','sku':'987654321','product_name':'Cleaning supplies','quantity':1,'line_cents':2000,'category':'Shopping & Supplies'}]}
    rid,_=store.put(owner,'receipt',receipt)
    txn=next(t for t in store.list(owner,'transaction') if t['date']=='2026-12-03' and t['merchant']=='Example Grocery')
    store.link(owner,rid,txn['id'])
    store.upsert_named(owner,'budget',['2026-12','USD','Food & Dining'],{'month':'2026-12','currency':'USD','category':'Food & Dining','limit_cents':50000})
