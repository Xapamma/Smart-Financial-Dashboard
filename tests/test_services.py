from io import BytesIO
import json
import os
from pathlib import Path
import pytest
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from finance.store import Store
from finance.domain import CATEGORIES, cents, validate_transaction, validate_receipt, allocate
from finance.importing import read_table, normalize_rows, import_transactions, pdf_statement_table, extract_text
from finance.receipts import parse_receipt_text, match_candidates, ai_json
from finance.categorizing import remember, suggestion, train_private_model, product_memory
from finance.analytics import spending_ledger, csv_bytes, workbook_bytes


def test_authentication_and_owner_isolation(store, owner, transaction):
    assert store.login('savanna_test','a-test-password-123')==owner
    assert store.login('savanna_test','wrong') is None
    other=store.register('other_user','another-test-password')
    rid,_=store.put(owner,'transaction',transaction)
    assert store.list(other,'transaction')==[]
    with pytest.raises(ValueError):store.get(other,'transaction',rid)
    with pytest.raises(ValueError):store.update_many(other,'transaction',[dict(transaction,id=rid)])
    assert store.get(owner,'transaction',rid)['description']=='Example Grocery'
    raw=store.path.read_bytes()
    assert b'Example Grocery' not in raw
    assert b'a-test-password-123' not in raw


def test_retry_limit(store,owner):
    for _ in range(5):assert store.login('savanna_test','wrong') is None
    assert store.login('savanna_test','a-test-password-123') is None


def test_persistence_and_missing_key(store,owner,transaction):
    store.put(owner,'transaction',transaction)
    reopened=Store(store.directory)
    assert reopened.list(owner,'transaction')[0]['amount_cents']==-1050
    (store.directory/'encryption.key').unlink()
    with pytest.raises(ValueError,match='key is missing'):Store(store.directory)


def test_money_and_sign_validation(transaction):
    assert cents('(1,234.56)')==-123456
    assert cents('2.345')==235
    assert cents('12.30-')==-1230
    with pytest.raises(ValueError):cents('NaN')
    with pytest.raises(ValueError):cents('')
    with pytest.raises(ValueError):validate_transaction(dict(transaction,amount_cents=1050),CATEGORIES)


def test_normalization_and_bad_rows():
    frame=read_table(b'Date,Description,Debit,Credit\n12/03/2026,Shop,10.50,\n12/04/2026,Payroll,,50.00\nBAD,Unknown,1.00,\n','bank.csv')
    rows,errors=normalize_rows(frame,{'date':'Date','description':'Description','debit':'Debit','credit':'Credit'},bank='Bank',account='Checking')
    assert [r['amount_cents'] for r in rows]==[-1050,5000]
    assert errors[0]['row']==3
    frame=pd.DataFrame({'d':['03/12/2026'],'x':['Shop'],'v':['12.30']})
    rows,_=normalize_rows(frame,{'date':'d','description':'x','amount':'v'},positive_expenses=True,dayfirst=True)
    assert rows[0]['date']=='2026-12-03' and rows[0]['amount_cents']==-1230


def test_import_duplicates_preserve_repeated_purchases(store,owner,transaction):
    assert import_transactions(store,owner,[transaction,transaction],CATEGORIES)==(2,0)
    assert import_transactions(store,owner,[transaction,transaction],CATEGORIES)==(0,2)
    assert import_transactions(store,owner,[transaction]*3,CATEGORIES)==(1,2)
    assert import_transactions(store,owner,[dict(transaction,account='Other')],CATEGORIES)==(1,0)
    with pytest.raises(ValueError):import_transactions(store,owner,[transaction,dict(transaction,date='bad')],CATEGORIES)
    assert len(store.list(owner,'transaction'))==4


def test_excel_read_and_pdf_statement_parser():
    stream=BytesIO();pd.DataFrame({'Date':['2026-12-03'],'Description':['Grocery'],'Amount':[-10.50]}).to_excel(stream,index=False)
    assert read_table(stream.getvalue(),'bank.xlsx').iloc[0]['Description']=='Grocery'
    text='Statement balance 9,000.00\n12-03 Grocery -10.50 900.00\n12/04 Payroll 500.00 1400.00\n'
    table=pdf_statement_table(text,2026)
    assert len(table)==2 and table.iloc[0]['Amount']=='-10.50'
    rows,errors=normalize_rows(table,{'date':'Date','description':'Description','amount':'Amount'})
    assert not errors and rows[0]['date']=='2026-12-03'


def test_receipt_parser_and_validation(receipt):
    text='Example Grocery\n12/03/2026\nMilk 12345678 6.00\nSoap 4.00\nSubtotal 10.00\nTax 0.50\nTotal 10.50\nCash 20.00\nChange 9.50'
    result=validate_receipt(parse_receipt_text(text),CATEGORIES)
    assert result['total_cents']==1050 and result['variance_cents']==0
    assert len(result['items'])==2 and result['items'][0]['sku']=='12345678'
    assert not parse_receipt_text('A shop\nTotal 2.00')['date']
    with pytest.raises(ValueError):validate_receipt(dict(receipt,date=''),CATEGORIES)


def test_real_ocr_image_and_scanned_pdf():
    import shutil
    if not shutil.which('tesseract'):pytest.skip('Tesseract executable not installed')
    image=Image.new('RGB',(1100,500),'white');draw=ImageDraw.Draw(image)
    font=ImageFont.truetype('DejaVuSans.ttf',36)
    draw.multiline_text((40,30),'EXAMPLE GROCERY\n12/03/2026\nMilk 6.00\nSoap 4.00\nTax 0.50\nTotal 10.50',font=font,fill='black',spacing=12)
    png=BytesIO();image.save(png,format='PNG')
    text=extract_text(png.getvalue(),'receipt.png')
    assert '10.50' in text and 'Milk' in text
    pdf=BytesIO();image.save(pdf,format='PDF',resolution=100)
    text=extract_text(pdf.getvalue(),'receipt.pdf')
    assert '10.50' in text and 'Milk' in text


def test_matching_no_double_count_and_link_guards(store,owner,transaction,receipt):
    tid,_=store.put(owner,'transaction',transaction);rid,_=store.put(owner,'receipt',receipt)
    ts=store.list(owner,'transaction');rs=store.list(owner,'receipt')
    assert match_candidates(rs[0],ts)[0]['id']==tid
    assert spending_ledger(ts,rs,[]).spending_cents.sum()==2100
    store.link(owner,rid,tid)
    ledger=spending_ledger(ts,rs,store.links(owner))
    assert ledger.spending_cents.sum()==1050
    assert ledger.groupby('category').spending_cents.sum().to_dict()=={'Food & Dining':630,'Shopping & Supplies':420}
    with pytest.raises(ValueError):store.update_many(owner,'transaction',[dict(transaction,id=tid,amount_cents=-2000)])
    assert store.get(owner,'transaction',tid)['amount_cents']==-1050
    with pytest.raises(ValueError):store.update_many(owner,'receipt',[dict(receipt,id=rid,total_cents=2000)])
    other=store.register('someone_else','another-long-password')
    with pytest.raises(ValueError):store.link(other,rid,tid)
    store.unlink(owner,rid);assert store.links(owner)==[]


def test_penny_allocation_and_refunds(transaction):
    assert sum(v for _,v in allocate(100,[{'line_cents':1,'category':'A'}]*3))==100
    ts=[dict(transaction,id='x'),dict(transaction,id='y',amount_cents=250,kind='refund'),
        dict(transaction,id='z',kind='transfer'),dict(transaction,id='w',status='excluded')]
    assert spending_ledger(ts,[],[]).spending_cents.sum()==800


def test_private_memory_product_names_and_model(store,owner,transaction):
    remember(store,owner,transaction)
    predicted=suggestion(transaction,CATEGORIES,store.list(owner,'rule'))
    assert predicted['method']=='Personal correction'
    assert suggestion(dict(transaction,amount_cents=1050),CATEGORIES,store.list(owner,'rule'))['method']!='Personal correction'
    product_memory(store,owner,'Test Shop',[{'sku':'00001234','product_name':'Milk'}],save=True)
    assert product_memory(store,owner,'Test Shop',[{'sku':'00001234'}])[0]['product_name']=='Milk'
    assert not product_memory(store,owner,'Other Shop',[{'sku':'00001234'}])[0].get('product_name')
    rows=[dict(transaction,description=('grocery milk bread '+str(i)),category='Food & Dining') for i in range(10)]
    rows += [dict(transaction,description=('rent apartment lease '+str(i)),category='Housing & Bills') for i in range(10)]
    model,n=train_private_model(rows)
    assert n==20 and model.predict(['rent apartment'])[0]=='Housing & Bills'
    with pytest.raises(ValueError):train_private_model(rows[:5])


def test_shared_rules_require_approval_and_authorization(store,owner,monkeypatch):
    store.share(owner,'Example Market','Food & Dining')
    assert store.approved_rules()=={}
    rid=store.shared(owner)[0]['id']
    with pytest.raises(ValueError):store.moderate(owner,rid,True)
    with pytest.raises(ValueError):store.shared(owner,admin=True)
    monkeypatch.setenv('FINANCE_ADMIN_USER','savanna_test')
    store.moderate(owner,rid,True)
    assert store.approved_rules()['example market']==('Food & Dining','')
    store.revoke_share(owner,rid);assert store.approved_rules()=={}


def test_exports_escape_formulas():
    frame=pd.DataFrame({'description':['=DANGEROUS()','+formula','ordinary'],'amount':[-1.0,2.0,3.0]})
    assert "'=DANGEROUS()" in csv_bytes(frame).decode('utf-8-sig')
    content=workbook_bytes({'Transactions':frame})
    from openpyxl import load_workbook
    sheet=load_workbook(BytesIO(content)).active
    assert sheet['A2'].data_type=='s' and sheet['B2'].value==-1


def test_ai_contract_and_consent(monkeypatch):
    import finance.receipts as module
    calls=[]
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,n):return json.dumps({'message':{'content':'{"category":"Food & Dining"}'}}).encode()
    def fake(request,timeout):calls.append(json.loads(request.data));return Response()
    monkeypatch.setattr(module,'urlopen',fake)
    assert ai_json('example')['category']=='Food & Dining'
    assert calls[0]['stream'] is False and calls[0]['format']=='json'
    with pytest.raises(ValueError,match='Consent'):ai_json('example','Hosted provider')
    monkeypatch.setenv('OLLAMA_URL','http://192.168.0.1:11434')
    with pytest.raises(ValueError,match='loopback'):ai_json('example')
    monkeypatch.setenv('FINANCE_REMOTE_AI_URL','https://example.invalid/v1/chat/completions')
    monkeypatch.setenv('FINANCE_REMOTE_AI_KEY','invented-test-token')
    class HostedResponse(Response):
        def read(self,n):return json.dumps({'choices':[{'message':{'content':'{"category":"Other"}'}}]}).encode()
    def hosted(request,timeout):
        assert request.get_header('Authorization')=='Bearer invented-test-token'
        return HostedResponse()
    monkeypatch.setattr(module,'urlopen',hosted)
    assert ai_json('example','Hosted provider',True)=={'category':'Other'}
