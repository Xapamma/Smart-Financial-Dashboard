"""Unified local Streamlit workspace. Run: streamlit run app.py"""
from __future__ import annotations

from datetime import date
import hashlib
import json
import os
from pathlib import Path
import secrets
import tempfile
import pandas as pd
import plotly.express as px
import streamlit as st

from finance.store import Store
from finance.domain import CATEGORIES, KINDS, STATUSES, cents, validate_transaction, validate_receipt
from finance.importing import (read_table, sheet_names, suggest_columns, extract_text,
    pdf_statement_table, normalize_rows, import_transactions)
from finance.categorizing import suggestion, remember, train_private_model, product_memory, ai_transaction
from finance.receipts import parse_receipt_text, ai_receipt, match_candidates
from finance.analytics import spending_ledger, recurring, export_transactions, csv_bytes, workbook_bytes

st.set_page_config(page_title='Smart Financial Dashboard', page_icon='◈', layout='wide')
st.markdown('''<style>
    .block-container {padding-top:2rem; padding-bottom:3rem; max-width:1450px;}
    [data-testid="stMetric"] {background:#f1f6f5; border-radius:12px; padding:16px;}
    [data-testid="stSidebar"] {background:#f1f6f5;}
</style>''', unsafe_allow_html=True)


def reset_session():
    for key in list(st.session_state): del st.session_state[key]


def money(amount, currency='USD'): return f'{currency} {amount/100:,.2f}'


def ui_error(exc):
    if isinstance(exc, ValueError): st.error(str(exc))
    else: st.error('This file or record could not be processed. Check its format and try again; your saved records remain available.')


def login_screen(store):
    st.title('Your finances, in one place')
    st.write('Bring bank statements and receipts together. Review the details, understand your spending, and keep the choices you make.')
    left, right = st.columns([1,1], gap='large')
    with left:
        tab1,tab2=st.tabs(['Sign in','Create a workspace'])
        with tab1:
            with st.form('login', clear_on_submit=True):
                username=st.text_input('Username', key='login_name')
                password=st.text_input('Password', type='password', key='login_password')
                submitted=st.form_submit_button('Sign in', type='primary')
            if submitted:
                uid=store.login(username,password)
                if uid:
                    reset_session();st.session_state.owner=uid;st.session_state.username=username.strip().lower();st.rerun()
                else: st.error('Sign-in failed. Check your credentials. After five failed attempts, wait five minutes.')
        with tab2:
            with st.form('register', clear_on_submit=True):
                name=st.text_input('Choose a username')
                pw=st.text_input('Choose a password (12+ characters)',type='password')
                confirm=st.text_input('Confirm password',type='password')
                create=st.form_submit_button('Create workspace')
            if create:
                try:
                    if pw!=confirm: raise ValueError('The passwords do not match.')
                    uid=store.register(name,pw)
                    reset_session();st.session_state.owner=uid;st.session_state.username=name.strip().lower();st.rerun()
                except ValueError as exc: ui_error(exc)
    with right:
        st.subheader('See how it works')
        st.write('Explore an isolated workspace with invented transactions, a matched receipt, and a category budget.')
        if st.button('Explore demo', key='demo', width='stretch'):
            from finance.demo import load_demo
            reset_session();temporary=tempfile.TemporaryDirectory(prefix='finance_demo_')
            demo=Store(temporary.name);owner=demo.register('demo',secrets.token_urlsafe(24));load_demo(demo,owner)
            st.session_state.demo_directory=temporary;st.session_state.owner=owner;st.session_state.username='demo';st.rerun()
        st.caption('Local workspaces persist on this computer. Uploads are temporary; only the reviewed records you save are retained. Demo data is temporary.')


def model_for_session(): return st.session_state.get('personal_model')


def get_suggestion(row):
    shared=STORE.approved_rules() if SETTINGS.get('use_shared') else None
    return suggestion(row,CATS,STORE.list(OWNER,'rule'),model_for_session(),shared)


def clear_imports(prefix):
    for key in list(st.session_state):
        if key.startswith(prefix): del st.session_state[key]


def dashboard():
    st.title('Overview')
    st.caption('Follow your cash flow, with receipt detail where you have it.')
    transactions=STORE.list(OWNER,'transaction');receipts=STORE.list(OWNER,'receipt');links=STORE.links(OWNER)
    if not transactions and not receipts:
        st.info('Start in Statements or Receipts, or add a transaction manually. Your dashboard fills in as you save records.')
        return
    include=st.toggle('Include unmatched receipts',value=True,help='Unmatched receipts add spending. Matching a receipt to its bank charge automatically removes the extra receipt total.')
    ledger=spending_ledger(transactions,receipts,links,include)
    if ledger.empty: st.info('There are no active transactions or receipts to summarize.');return
    a,b,c=st.columns([1,2,2]);currency=a.selectbox('Currency',sorted(ledger.currency.unique()),key='overview_currency')
    period=b.selectbox('Time window',['All time','This month','Year to date','Custom'])
    start=date.fromisoformat(ledger.date.min());end=date.fromisoformat(ledger.date.max())
    if period=='This month': start=date.today().replace(day=1);end=date.today()
    elif period=='Year to date': start=date.today().replace(month=1,day=1);end=date.today()
    elif period=='Custom':
        dates=c.date_input('Date range',(start,end),key='overview_dates')
        if len(dates)!=2: st.info('Choose a start and end date.');return
        start,end=dates
    data=ledger[(ledger.currency==currency)&(ledger.date>=start.isoformat())&(ledger.date<=end.isoformat())].copy()
    income=int(data.income_cents.sum());spending=int(data.spending_cents.sum())
    cols=st.columns(4)
    for col,label,value in zip(cols,['Income','Net spending','Net cash flow','Needs review'],
        [money(income,currency),money(spending,currency),money(income-spending,currency),str(sum(not t.get('reviewed') for t in transactions if t['status']=='active'))]):col.metric(label,value)
    st.caption('Net spending includes refunds. Transfers and excluded rows are omitted. Receipt tax, tips, and discounts are distributed across item categories. Currencies are summarized separately.')
    if data.empty: st.info('No records in this date range.');return
    data['month']=data.date.str[:7]
    monthly=data.groupby('month',as_index=False)[['income_cents','spending_cents']].sum()
    monthly['Income']=monthly.income_cents/100;monthly['Spending']=monthly.spending_cents/100
    col1,col2=st.columns([3,2])
    with col1:
        st.subheader('Cash flow over time')
        st.plotly_chart(px.bar(monthly,x='month',y=['Income','Spending'],barmode='group',color_discrete_sequence=['#19766b','#d49a55'],labels={'value':currency,'month':'Month','variable':''}),width='stretch')
    with col2:
        st.subheader('Spending by category')
        cat=data.groupby('category',as_index=False).spending_cents.sum();cat['Spending']=cat.spending_cents/100
        st.plotly_chart(px.bar(cat.sort_values('Spending'),x='Spending',y='category',orientation='h',color_discrete_sequence=['#19766b'],labels={'category':''}),width='stretch')
    st.subheader('Merchant breakdown')
    vendors=data.groupby('merchant',as_index=False).spending_cents.sum().sort_values('spending_cents',ascending=False)
    vendors['Spending']=vendors.spending_cents/100;st.dataframe(vendors[['merchant','Spending']],hide_index=True,width='stretch')
    with st.expander('Possible recurring payments'):
        st.caption('A suggestion based on at least three similarly sized payments roughly a month apart. Review before treating these as subscriptions.')
        st.dataframe(recurring([t for t in transactions if t['currency']==currency]),hide_index=True,width='stretch')


def statements():
    st.title('Bank statements')
    st.write('Combine CSV, Excel, and PDF exports into one consistent transaction list. Preview each mapping before saving.')
    nonce=st.session_state.get('statement_nonce',0)
    uploads=st.file_uploader('Upload statements',type=['csv','xlsx','xls','pdf'],accept_multiple_files=True,key=f'upload_statement_{nonce}')
    if len(uploads)>20 or sum(u.size for u in uploads)>50*1024*1024:
        st.error('Use at most 20 statement files and 50 MB in a batch.');return
    st.caption('Maximum 20 MB per file and 20,000 rows per table. PDF extraction needs a date-led transaction layout; inspect dates and amount columns carefully.')
    profiles={p['name']:p for p in STORE.list(OWNER,'profile')}
    batches=[];blocked=False
    for index,upload in enumerate(uploads):
        raw=upload.getvalue();filekey=hashlib.sha256(raw).hexdigest()[:14]+'_'+str(index)
        with st.expander(upload.name,expanded=True):
            choices=['Automatic mapping',*profiles]
            profile_name=st.selectbox('Saved bank format',choices,key='profile_'+filekey)
            profile=profiles.get(profile_name,{})
            filekey+='_'+hashlib.sha256(profile_name.encode()).hexdigest()[:8]
            c1,c2,c3=st.columns(3)
            bank=c1.text_input('Bank',value=profile.get('bank',''),key='bank_'+filekey)
            account=c2.text_input('Account nickname',value=profile.get('account',''),key='account_'+filekey,help='Use a nickname, such as Checking. Avoid an account number.')
            currency=c3.text_input('Currency',value=profile.get('currency','USD'),max_chars=3,key='currency_'+filekey).upper()
            frame=None
            try:
                if upload.name.lower().endswith('.pdf'):
                    year=st.number_input('Year for dates without a year',min_value=1900,max_value=2200,value=date.today().year,key='year_'+filekey)
                    pos=st.selectbox('Amount position on each PDF line',['first','last'],key='pos_'+filekey,help='Use first when a running balance follows the transaction amount.')
                    extraction_key=f'bank_pdf_{filekey}_{year}_{pos}'
                    if st.button('Extract PDF transactions',key='extract_'+filekey):
                        with st.spinner('Reading PDF…'):
                            text=extract_text(raw,upload.name);st.session_state[extraction_key]=(pdf_statement_table(text,year,pos),text)
                    if extraction_key in st.session_state:
                        frame,text=st.session_state[extraction_key]
                        with st.expander('Extracted text for comparison'):st.text(text[:30_000])
                    else: blocked=True;st.info('Extract this PDF before importing the batch.')
                else:
                    skip=st.number_input('Header rows to skip',min_value=0,max_value=100,value=0,key='skip_'+filekey)
                    sheets=sheet_names(raw,upload.name)
                    sheet=st.selectbox('Worksheet',sheets,key='sheet_'+filekey) if sheets else 0
                    frame=read_table(raw,upload.name,sheet=sheet,skiprows=skip)
                if frame is None:continue
                if frame.empty:blocked=True;st.warning('No transaction rows found. Use a CSV export or paste a transaction manually.');continue
                st.dataframe(frame.head(8),hide_index=True,width='stretch')
                guesses=suggest_columns(frame.columns);guesses.update({k:v for k,v in profile.get('mapping',{}).items() if v in frame.columns})
                mapping={};opts=['',*frame.columns]
                with st.expander('Column mapping',expanded=True):
                    columns=st.columns(3)
                    for i,key in enumerate(['date','description','amount','debit','credit','merchant','category','subcategory','bank','account']):
                        mapping[key]=columns[i%3].selectbox(key.replace('_',' ').title(),opts,index=opts.index(guesses.get(key,'')),key=f'map_{filekey}_{key}')
                positive=st.checkbox('Positive amounts represent purchases / expenses',value=profile.get('positive_expenses',False),key='positive_'+filekey,help='Leave off for exports where purchases are negative. Debit/credit columns use credit minus debit.')
                dayfirst=st.checkbox('Dates use day/month/year',value=profile.get('dayfirst',False),key='dayfirst_'+filekey)
                trust=st.checkbox('These category labels were already reviewed by me',value=False,key='trust_'+filekey)
                rows,errors=normalize_rows(frame,mapping,positive_expenses=positive,bank=bank,account=account,currency=currency,dayfirst=dayfirst)
                for row in rows:
                    if row['category'] not in CATS:
                        errors.append({'row':row['source_row'],'error':f"Add the category '{row['category']}' in Settings, or unmap that category column."})
                    row['reviewed']=trust
                    if row['category']=='Other':
                        answer=get_suggestion(row);row.update({k:v for k,v in answer.items() if k in ['category','subcategory','merchant','method','confidence']})
                        row['reviewed']=answer['method']=='Personal correction'
                st.caption(f'{len(rows):,} normalized rows; {sum(r["status"]=="excluded" for r in rows):,} flagged for exclusion; {len(errors):,} rows or labels need attention.')
                if errors:
                    st.dataframe(pd.DataFrame(errors),hide_index=True,width='stretch')
                    skip_bad=st.checkbox('Import valid rows and skip rows listed above',key='skipbad_'+filekey)
                    if skip_bad: rows=[r for r in rows if r['source_row'] not in {e['row'] for e in errors}]
                    else:blocked=True
                if not bank.strip() or not account.strip():blocked=True;st.info('Enter the bank and account nickname for duplicate detection.')
                preview=pd.DataFrame([{k:v for k,v in r.items() if k in ['date','description','amount_cents','kind','category','status']} for r in rows])
                st.dataframe(preview.head(30),hide_index=True,width='stretch')
                save_profile=st.checkbox('Remember this bank format',key='save_profile_'+filekey)
                batches.append((rows,upload.name,dict(name=bank+' / '+account,bank=bank,account=account,currency=currency,mapping=mapping,positive_expenses=positive,dayfirst=dayfirst),save_profile))
            except Exception as exc:blocked=True;ui_error(exc)
    if uploads and st.button('Save statement batch',type='primary',disabled=blocked or not batches):
        try:
            # Validate every file before writing any file in the batch.
            for rows,_,_,_ in batches:
                for row in rows:validate_transaction(row,CATS)
            inserted=skipped=0
            for rows,name,profile,save_profile in batches:
                added,duplicates=import_transactions(STORE,OWNER,rows,CATS,name);inserted+=added;skipped+=duplicates
                if save_profile:STORE.upsert_named(OWNER,'profile',profile['name'],profile)
            clear_imports('bank_pdf_');st.session_state.statement_nonce=nonce+1
            st.session_state.flash=f'Saved {inserted} transactions; skipped {skipped} overlapping copies. Review suggestions in Transactions.';st.rerun()
        except Exception as exc:ui_error(exc)
    st.divider();st.subheader('Add a transaction manually')
    with st.form('manual_transaction',clear_on_submit=True):
        c1,c2,c3=st.columns(3)
        d=c1.date_input('Date',key='manual_date');description=c2.text_input('Description',key='manual_description');amount=c3.number_input('Amount (positive magnitude)',min_value=0.01,value=1.0,step=0.01)
        kind=c1.selectbox('Type',KINDS);category=c2.selectbox('Category',list(CATS));subcategory=c3.text_input('Subcategory (optional)')
        transfer_direction=c1.selectbox('Transfer direction',['Outgoing','Incoming'],help='Used only when Type is transfer.')
        merchant=c1.text_input('Merchant');bank=c2.text_input('Bank',value='Manual');account=c3.text_input('Account nickname',value='Cash')
        currency=c1.text_input('Currency',value='USD',max_chars=3,key='manual_currency')
        submitted=st.form_submit_button('Save transaction')
    if submitted:
        try:
            row=validate_transaction({'date':d,'description':description,'merchant':merchant or description,'bank':bank,'account':account,'currency':currency,
                'amount_cents':-cents(amount) if kind=='expense' or (kind=='transfer' and transfer_direction=='Outgoing') else cents(amount),'kind':kind,'category':category,'subcategory':subcategory,'status':'active','reviewed':True,'notes':''},CATS)
            STORE.put(OWNER,'transaction',row);st.session_state.flash='Transaction saved.';st.rerun()
        except Exception as exc:ui_error(exc)


def transactions_page():
    st.title('Transactions')
    rows=STORE.list(OWNER,'transaction')
    if not rows:st.info('Import statements or add a manual transaction first.');return
    a,b,c=st.columns(3)
    query=a.text_input('Search description or merchant')
    view=b.selectbox('Show',['Needs review','All','Excluded'])
    currencies=sorted({r['currency'] for r in rows});currency=c.selectbox('Currency',currencies,key='txn_currency')
    selected=[r for r in rows if r['currency']==currency and (view=='All' or (view=='Excluded' and r['status']=='excluded') or (view=='Needs review' and r['status']=='active' and not r.get('reviewed')))]
    if query:
        from difflib import SequenceMatcher
        selected=[r for r in selected if query.casefold() in (r['description']+' '+r['merchant']).casefold() or SequenceMatcher(None,query.casefold(),r['merchant'].casefold()).ratio()>=.65]
    st.caption('Edit suggestions, mark approved rows Reviewed, and save. Expenses are negative; income and refunds are positive. Set Status to excluded to remove a row from analytics, or active to restore it.')
    if not selected:st.success('No transactions match this view.');return
    if len(selected)>500:st.info('Showing the first 500 matching rows. Narrow the search to review more.');selected=selected[:500]
    table=pd.DataFrame([{'id':r['id'],'reviewed':bool(r.get('reviewed')),'date':r['date'],'description':r['description'],'merchant':r['merchant'],
        'amount':r['amount_cents']/100,'kind':r['kind'],'category':r['category'],'subcategory':r['subcategory'],'status':r['status'],
        'bank':r['bank'],'account':r['account'],'notes':r.get('notes','')} for r in selected])
    with st.expander('Suggestion sources and model scores'):
        st.dataframe(pd.DataFrame([{'Date':r['date'],'Description':r['description'],'Category':r['category'],
            'Source':r.get('method','Imported / manual label'),'Model score':r.get('confidence')} for r in selected]),hide_index=True,width='stretch')
    edited=st.data_editor(table,hide_index=True,width='stretch',disabled=['id'],key='transaction_editor_'+str(st.session_state.get('transaction_revision',0)),
        column_config={'category':st.column_config.SelectboxColumn(options=list(CATS),required=True),'kind':st.column_config.SelectboxColumn(options=KINDS,required=True),
                       'status':st.column_config.SelectboxColumn(options=STATUSES,required=True),'amount':st.column_config.NumberColumn(format='%.2f')})
    learn=st.checkbox('Remember approved corrections for matching descriptions',value=True)
    if st.button('Save transaction changes',type='primary'):
        try:
            by_id={r['id']:r for r in selected};updates=[]
            for record in edited.to_dict('records'):
                row=dict(by_id[record['id']],**record);row['amount_cents']=cents(record['amount']);row.pop('amount',None)
                row=validate_transaction(row,CATS)
                if row!=by_id[record['id']]:updates.append(row)
            STORE.update_many(OWNER,'transaction',updates)
            if learn:
                for row in updates:
                    if row.get('reviewed'):remember(STORE,OWNER,row)
            st.session_state.pop('personal_model',None);st.session_state.transaction_revision=st.session_state.get('transaction_revision',0)+1
            st.session_state.flash='Changes saved. Personal ML can be retrained from your approved labels.';st.rerun()
        except Exception as exc:ui_error(exc)
    with st.expander('Suggest categories again'):
        st.write('Apply your current correction memory and trained model to unreviewed rows in this view.')
        if st.button('Refresh suggestions'):
            updates=[]
            for row in selected:
                if row.get('reviewed'):continue
                answer=get_suggestion(row);updates.append(dict(row,**{k:v for k,v in answer.items() if k in ['category','subcategory','merchant','method','confidence']}))
            STORE.update_many(OWNER,'transaction',updates);st.session_state.transaction_revision=st.session_state.get('transaction_revision',0)+1;st.rerun()
    with st.expander('AI suggestion for one transaction'):
        rid=st.selectbox('Transaction',[r['id'] for r in selected],format_func=lambda i:next(r['description'] for r in selected if r['id']==i))
        mode=st.selectbox('AI service',['Ollama','Hosted provider'],key='txn_ai_mode')
        consent=st.checkbox('Send this description to the configured hosted provider; charges may apply',key='txn_remote_consent') if mode=='Hosted provider' else False
        if st.button('Get AI suggestion',disabled=mode=='Hosted provider' and not consent):
            try:
                row=STORE.get(OWNER,'transaction',rid)
                with st.spinner('Requesting suggestion…'):answer=ai_transaction(row,CATS,mode,consent)
                st.session_state.transaction_ai=(rid,answer)
            except Exception as exc:ui_error(exc)
        if st.session_state.get('transaction_ai',(None,))[0]==rid:
            _,answer=st.session_state.transaction_ai;st.write(answer)
            if st.button('Use suggestion for review'):
                row=STORE.get(OWNER,'transaction',rid);row.update(answer);row['reviewed']=False
                STORE.update_many(OWNER,'transaction',[row]);st.session_state.pop('transaction_ai');st.session_state.transaction_revision=st.session_state.get('transaction_revision',0)+1;st.rerun()


def receipt_editor(draft, key):
    a,b,c=st.columns(3)
    vendor=a.text_input('Vendor',value=draft.get('vendor',''),key=key+'_vendor')
    receipt_date=b.text_input('Receipt date (YYYY-MM-DD)',value=draft.get('date',''),key=key+'_date')
    currency=c.text_input('Currency',value=draft.get('currency','USD'),max_chars=3,key=key+'_currency')
    cols=st.columns(4);totals={}
    for col,name in zip(cols,['total','tax','tip','discount']):
        totals[name+'_cents']=cents(col.number_input(name.title(),min_value=0.0,value=draft.get(name+'_cents',0)/100,step=.01,key=key+'_'+name))
    items=product_memory(STORE,OWNER,vendor,draft.get('items',[]))
    frame=pd.DataFrame([{'name':i['name'],'sku':i.get('sku',''),'product_name':i.get('product_name',''),'quantity':float(i.get('quantity',1)),
        'line_total':i['line_cents']/100,'category':i.get('category','Other')} for i in items],columns=['name','sku','product_name','quantity','line_total','category'])
    edited=st.data_editor(frame,num_rows='dynamic',hide_index=True,width='stretch',key=key+'_items',column_config={
        'sku':st.column_config.TextColumn('SKU / product code'),'name':st.column_config.TextColumn('Printed item name'),
        'product_name':st.column_config.TextColumn('Reviewed product name'),'quantity':st.column_config.NumberColumn(min_value=.001),
        'line_total':st.column_config.NumberColumn('Line total',min_value=0,format='%.2f'),
        'category':st.column_config.SelectboxColumn(options=list(CATS),required=True)})
    output=[]
    for i in edited.fillna('').to_dict('records'):
        if not str(i['name']).strip():continue
        output.append(dict(i,line_cents=cents(i['line_total']),quantity=float(i['quantity'] or 1),category=i['category'] or 'Other'))
    variance=totals['total_cents']-(sum(i['line_cents'] for i in output)+totals['tax_cents']+totals['tip_cents']-totals['discount_cents'])
    if variance:st.warning(f'Item totals + tax + tip − discount differ from the charged total by {money(variance,currency)}. Check OCR and quantities before saving.')
    else:st.success('Receipt totals reconcile.')
    st.caption('Line total includes the whole quantity on that line. Product names are your reviewed names; retailer-specific SKU choices are remembered only in your workspace.')
    acknowledge=st.checkbox('I reviewed the receipt totals and item details',key=key+'_ack')
    return dict(vendor=vendor,date=receipt_date,currency=currency,items=output,**totals),acknowledge


def receipts_page():
    st.title('Receipts & items')
    create,browse=st.tabs(['Add a receipt','Saved receipts'])
    with create:
        nonce=st.session_state.get('receipt_nonce',0)
        uploads=st.file_uploader('Receipt pages (one receipt at a time)',type=['pdf','jpg','jpeg','png','txt'],accept_multiple_files=True,key=f'upload_receipt_{nonce}')
        if len(uploads)>40 or sum(u.size for u in uploads)>40*1024*1024:
            st.error('Use at most 40 receipt files and 40 MB for one receipt.');return
        st.caption('Upload all pages for a single receipt together, in order. PDFs and images use local OCR when needed. Raw uploads are cleared from this app after saving.')
        if st.button('Extract receipt text',disabled=not uploads):
            try:
                with st.spinner('Reading receipt pages…'):
                    texts=[extract_text(u.getvalue(),u.name) for u in uploads]
                    st.session_state.receipt_text='\n'.join(texts)[:100_000]
                st.session_state.pop('receipt_draft',None)
            except Exception as exc:ui_error(exc)
        text=st.text_area('Extracted text / paste receipt text',height=180,key='receipt_text')
        a,b=st.columns(2)
        mode=a.selectbox('Extraction method',['Local text parser','Ollama','Hosted provider'],key='receipt_mode')
        consent=b.checkbox('Send receipt text to the configured hosted provider; charges may apply',key='receipt_consent') if mode=='Hosted provider' else False
        if st.button('Build editable receipt',disabled=not text.strip() or (mode=='Hosted provider' and not consent)):
            try:
                with st.spinner('Structuring receipt…'):
                    draft=parse_receipt_text(text) if mode=='Local text parser' else ai_receipt(text,CATS,mode,consent)
                for item in draft['items']:
                    if item['category']=='Other':
                        item['category']=suggestion({'description':item['name'],'merchant':draft['vendor'],'amount_cents':-item['line_cents'],'kind':'expense'},CATS)['category']
                st.session_state.receipt_draft=draft;st.session_state.receipt_editor_revision=st.session_state.get('receipt_editor_revision',0)+1
            except Exception as exc:ui_error(exc)
        if st.button('Enter a receipt manually'):
            st.session_state.receipt_draft={'vendor':'','date':'','currency':'USD','items':[]}
            st.session_state.receipt_editor_revision=st.session_state.get('receipt_editor_revision',0)+1
        if 'receipt_draft' in st.session_state:
            try:
                receipt,ack=receipt_editor(st.session_state.receipt_draft,'new_receipt_'+str(st.session_state.get('receipt_editor_revision',0)))
                separate=st.checkbox('Record as a separate purchase even if an identical receipt is already saved',key='separate_receipt')
                if st.button('Save receipt',type='primary',disabled=not ack):
                    receipt=validate_receipt(receipt,CATS)
                    fingerprint=STORE.fingerprint([receipt['vendor'].casefold(),receipt['date'],receipt['currency'],receipt['total_cents'],receipt['items']])
                    _,created=STORE.put(OWNER,'receipt',receipt,None if separate else fingerprint)
                    product_memory(STORE,OWNER,receipt['vendor'],receipt['items'],save=True)
                    st.session_state.pop('receipt_draft',None);st.session_state.pop('receipt_text',None);st.session_state.receipt_nonce=nonce+1
                    st.session_state.flash='Receipt saved. Match it to a bank charge in Matching.' if created else 'This exact receipt is already saved.';st.rerun()
            except Exception as exc:ui_error(exc)
    with browse:
        receipts=STORE.list(OWNER,'receipt')
        if not receipts:st.info('Your saved receipts appear here.');return
        rid=st.selectbox('Receipt',[r['id'] for r in receipts],format_func=lambda i:next(f"{r['date']} · {r['vendor']} · {money(r['total_cents'],r['currency'])}" for r in receipts if r['id']==i))
        receipt=STORE.get(OWNER,'receipt',rid)
        try:
            edited,ack=receipt_editor(receipt,'saved_receipt_'+rid+'_'+str(st.session_state.get('receipt_revision',0)))
            if st.button('Save receipt changes',disabled=not ack):
                edited=validate_receipt(dict(edited,id=rid),CATS);STORE.update_many(OWNER,'receipt',[edited]);product_memory(STORE,OWNER,edited['vendor'],edited['items'],save=True)
                st.session_state.receipt_revision=st.session_state.get('receipt_revision',0)+1;st.session_state.flash='Receipt updated.';st.rerun()
        except Exception as exc:ui_error(exc)


def matching_page():
    st.title('Match receipts to bank charges')
    st.write('Confirm suggested matches to keep item-level categories without counting the purchase twice. Matches require the same currency and exact charged total.')
    receipts=STORE.list(OWNER,'receipt');transactions=STORE.list(OWNER,'transaction');links=STORE.links(OWNER)
    linked_receipts={l['receipt'] for l in links};linked_transactions={l['transaction_id'] for l in links}
    pending=[r for r in receipts if r['id'] not in linked_receipts]
    if pending:
        rid=st.selectbox('Unmatched receipt',[r['id'] for r in pending],format_func=lambda i:next(f"{r['date']} · {r['vendor']} · {money(r['total_cents'],r['currency'])}" for r in pending if r['id']==i))
        receipt=next(r for r in pending if r['id']==rid)
        candidates=match_candidates(receipt,transactions,linked_transactions)
        all_dates=st.checkbox('Show exact-amount matches outside the seven-day window')
        if all_dates:candidates=[t for t in transactions if t['id'] not in linked_transactions and t['kind']=='expense' and t['status']=='active' and t['currency']==receipt['currency'] and -t['amount_cents']==receipt['total_cents']]
        if candidates:
            tid=st.selectbox('Bank charge',[t['id'] for t in candidates],format_func=lambda i:next(f"{t['date']} · {t['merchant']} · {t['bank']} / {t['account']}" for t in candidates if t['id']==i))
            if st.button('Confirm match',type='primary'):
                try:STORE.link(OWNER,rid,tid);st.session_state.flash='Match saved. This purchase counts once.';st.rerun()
                except Exception as exc:ui_error(exc)
        else:st.info('No matching charge yet. Import the bank statement, or check the receipt total and currency.')
    else:st.info('All saved receipts are matched, or no receipts have been added yet.')
    if links:
        st.subheader('Confirmed matches')
        by_id={r['id']:r for r in receipts};by_tx={t['id']:t for t in transactions}
        table=[{'Receipt':l['receipt'],'Date':by_id[l['receipt']]['date'],'Vendor':by_id[l['receipt']]['vendor'],'Bank charge':by_tx[l['transaction_id']]['description']} for l in links]
        st.dataframe(pd.DataFrame(table),hide_index=True,width='stretch')
        unlink=st.selectbox('Receipt to unlink',[l['receipt'] for l in links],format_func=lambda i:by_id[i]['vendor']+' · '+by_id[i]['date'])
        if st.button('Unlink match'):STORE.unlink(OWNER,unlink);st.rerun()


def budget_page():
    st.title('Budgets')
    st.write('Set category spending limits for a month. Matched receipt items supply the spending categories.')
    a,b,c=st.columns(3);month=a.date_input('Budget month',value=date.today().replace(day=1)).strftime('%Y-%m')
    currency=b.text_input('Budget currency',value='USD',max_chars=3).upper();category=c.selectbox('Budget category',list(CATS))
    budgets=STORE.list(OWNER,'budget');existing=next((r for r in budgets if (r['month'],r['currency'],r['category'])==(month,currency,category)),None)
    with st.form('save_budget'):
        limit=st.number_input('Monthly limit',min_value=0.01,value=existing['limit_cents']/100 if existing else 300.0,step=10.0)
        save=st.form_submit_button('Save budget')
    if save:
        try:
            if len(currency)!=3 or not currency.isalpha():raise ValueError('Enter a three-letter currency code.')
            STORE.upsert_named(OWNER,'budget',[month,currency,category],{'month':month,'currency':currency,'category':category,'limit_cents':cents(limit)})
            st.session_state.flash='Budget saved.';st.rerun()
        except Exception as exc:ui_error(exc)
    ledger=spending_ledger(STORE.list(OWNER,'transaction'),STORE.list(OWNER,'receipt'),STORE.links(OWNER))
    records=[]
    for budget in budgets:
        if budget['month']!=month or budget['currency']!=currency:continue
        used=int(ledger.loc[(ledger.date.str[:7]==month)&(ledger.currency==currency)&(ledger.category==budget['category']),'spending_cents'].sum()) if not ledger.empty else 0
        records.append({'Category':budget['category'],'Limit':budget['limit_cents']/100,'Spent':used/100,'Remaining':(budget['limit_cents']-used)/100})
        st.write(f"**{budget['category']}** · {money(used,currency)} of {money(budget['limit_cents'],currency)}")
        st.progress(min(1.0,max(0.0,used/budget['limit_cents'])))
    if records:
        frame=pd.DataFrame(records);st.dataframe(frame,hide_index=True,width='stretch')
        st.download_button('Download budget CSV',csv_bytes(frame),'budget_'+month+'.csv','text/csv')
    else:st.info('Save a category limit for this month to start tracking it.')


def export_page():
    st.title('Export your workspace')
    rows=STORE.list(OWNER,'transaction');receipts=STORE.list(OWNER,'receipt');links=STORE.links(OWNER)
    currencies=sorted({r['currency'] for r in rows}|{r['currency'] for r in receipts})
    if not currencies:st.info('Add transactions or receipts to export.');return
    currency=st.selectbox('Export currency',currencies)
    selected=[r for r in rows if r['currency']==currency];selected_receipts=[r for r in receipts if r['currency']==currency]
    canonical=export_transactions(selected)
    ledger=spending_ledger(selected,selected_receipts,links)
    receipt_items=pd.DataFrame([{'receipt_id':r['id'],'date':r['date'],'vendor':r['vendor'],'currency':r['currency'],'receipt_total':r['total_cents']/100,
        'item':i['name'],'product_name':i.get('product_name',''),'sku':i.get('sku',''),'quantity':i['quantity'],'line_total':i['line_cents']/100,'category':i['category']} for r in selected_receipts for i in r['items']])
    st.download_button('Categorized transactions CSV (nine-column format)',csv_bytes(canonical),f'transactions_{currency}.csv','text/csv')
    st.download_button('Receipt items CSV',csv_bytes(receipt_items),f'receipt_items_{currency}.csv','text/csv')
    st.download_button('Workbook: transactions, receipts, spending ledger',workbook_bytes({'Transactions':canonical,'Receipt items':receipt_items,'Spending ledger':ledger}),f'financial_workspace_{currency}.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    backup={kind:STORE.list(OWNER,kind) for kind in ['transaction','receipt','budget','profile','rule','product']}
    backup.update(schema_version=1,settings=SETTINGS,links=links)
    st.download_button('Full workspace records (JSON)',json.dumps(backup,indent=2).encode(),'workspace_records.json','application/json')
    st.caption('Downloads contain your financial data. CSV and workbook text cells are escaped to prevent spreadsheet formulas. The nine-column CSV contains active transactions for the chosen currency; the JSON includes excluded records and all currencies. Keep a copy of your local data directory and encryption key to restore the complete app database.')


def settings_page():
    st.title('Settings & learning')
    st.subheader('Your categories')
    frame=pd.DataFrame([{'Category':cat,'Subcategories':', '.join(subs)} for cat,subs in CATS.items()])
    st.dataframe(frame,hide_index=True,width='stretch')
    with st.form('add_category',clear_on_submit=True):
        category=st.text_input('New category or existing category to expand')
        subs=st.text_input('Subcategories, separated by commas')
        save=st.form_submit_button('Save category')
    if save:
        try:
            category=category.strip()[:100];subcategories=[s.strip()[:100] for s in subs.split(',') if s.strip()]
            if not category:raise ValueError('Enter a category name.')
            settings=dict(SETTINGS);categories={k:list(v) for k,v in CATS.items()};categories.setdefault(category,[])
            categories[category]=list(dict.fromkeys(categories[category]+subcategories));settings['categories']=categories
            STORE.save_settings(OWNER,settings);st.rerun()
        except Exception as exc:ui_error(exc)
    st.subheader('Personal categorization')
    st.write('Your approved description corrections are remembered separately from other users. You can also train a local SGD classifier on your reviewed transactions. Its scores are suggestions, not calibrated probabilities or the benchmark’s reported accuracy.')
    st.caption(f"{len(STORE.list(OWNER,'rule'))} remembered description rules · {len(STORE.list(OWNER,'product'))} reviewed retailer/SKU product names")
    if st.button('Train / refresh my model'):
        try:
            with st.spinner('Learning from your approved labels…'):model,n=train_private_model(STORE.list(OWNER,'transaction'))
            st.session_state.personal_model=model;st.session_state.model_rows=n;st.success(f'Trained on {n} reviewed transactions. Refresh suggestions in Transactions to apply it.')
        except Exception as exc:ui_error(exc)
    if model_for_session() is not None:st.caption(f"Personal model is available in this signed-in session ({st.session_state.model_rows} training rows). Retrain after approving more labels.")
    st.subheader('Optional shared learning on this installation')
    shared=st.toggle('Use approved shared merchant/category rules',value=bool(SETTINGS.get('use_shared')),key='shared_optin')
    if shared!=bool(SETTINGS.get('use_shared')):STORE.save_settings(OWNER,dict(SETTINGS,use_shared=shared));st.rerun()
    st.caption('Sharing is optional. A contribution contains only the merchant name and category labels you explicitly submit. It excludes descriptions, dates, amounts, receipts, and account details. An installation administrator must approve it before opted-in users can use it.')
    with st.form('share_rule',clear_on_submit=True):
        merchant=st.text_input('Merchant name to contribute')
        cat=st.selectbox('Shared category',list(CATS))
        share=st.form_submit_button('Submit merchant/category rule for review')
    if share:
        try:STORE.share(OWNER,merchant,cat);st.success('Contribution submitted for administrator review.')
        except Exception as exc:ui_error(exc)
    contributions=STORE.shared(OWNER)
    if contributions:
        st.dataframe(pd.DataFrame(contributions).drop(columns=['id']),hide_index=True,width='stretch')
        rid=st.selectbox('Your contribution to withdraw',[r['id'] for r in contributions],format_func=lambda i:next(r['merchant'] for r in contributions if r['id']==i))
        if st.button('Withdraw contribution'):STORE.revoke_share(OWNER,rid);st.rerun()
    if st.session_state.username==os.environ.get('FINANCE_ADMIN_USER','').lower():
        with st.expander('Administrator: review shared contributions'):
            pending=STORE.shared(OWNER,admin=True)
            if pending:
                rid=st.selectbox('Contribution',[r['id'] for r in pending],format_func=lambda i:next(r['merchant']+' → '+r['category'] for r in pending if r['id']==i))
                c1,c2=st.columns(2)
                if c1.button('Approve shared rule'):STORE.moderate(OWNER,rid,True);st.rerun()
                if c2.button('Revoke approval'):STORE.moderate(OWNER,rid,False);st.rerun()
            else:st.info('No contributions yet.')
    st.subheader('AI services')
    st.write('The app works with manual review and local rules. Ollama is optional for receipt extraction and transaction suggestions. Hosted inference is optional and requires a separate consent checkbox each time text is sent.')
    st.code('ollama pull gemma3:4b\nollama serve',language='bash')
    st.caption('Configure model names and provider credentials on the host, using the setup guide. Keys are never stored in your financial database or requested in chat.')
    st.subheader('Privacy & persistence')
    st.write('Saved financial record payloads are encrypted in the local SQLite database. Passwords use salted scrypt hashes. Uploaded documents and raw OCR text are not saved to the database. Back up the database and its encryption key together. The person controlling this computer can access its key; use disk encryption and a private OS account for device protection.')


def comparison_page():
    st.title('Model comparison & credits')
    root=Path(__file__).parent/'full_comparison/output'
    st.write('These are the completed combined-data research results. The app’s personal model learns from the reviewed transactions in your own workspace; the research table does not measure that newly trained model.')
    path=root/'full_ml_comparison_scores.csv'
    if path.exists():st.dataframe(pd.read_csv(path),hide_index=True,width='stretch')
    image=root/'full_ml_comparison.png'
    if image.exists():st.image(str(image))
    for name in ['full_ml_comparison_executive_summary.pdf','full_ml_comparison_report.pdf']:
        path=root/name
        if path.exists():st.download_button(name,path.read_bytes(),name,'application/pdf')
    credits=root/'SOURCES_AND_CREDITS.md'
    if credits.exists():
        with st.expander('Research datasets, models, and credits'):st.markdown(credits.read_text())
    app_credits=Path(__file__).parent/'docs/APP_CREDITS.md'
    if app_credits.exists():
        with st.expander('App origins and dependencies'):st.markdown(app_credits.read_text())


directory=os.environ.get('FINANCE_DATA_DIR',str(Path.home()/'.smart-financial-dashboard'))
if st.session_state.get('demo_directory') is not None:directory=st.session_state.demo_directory.name
try:STORE=Store(directory)
except Exception:
    st.error('The workspace could not be opened. Check directory permissions and keep its original encryption key with the database.');st.stop()
if not st.session_state.get('owner'):
    login_screen(STORE);st.stop()
OWNER=st.session_state.owner;SETTINGS=STORE.settings(OWNER);CATS=SETTINGS['categories']
with st.sidebar:
    st.title('◈ Smart Finance')
    st.caption('Statements. Receipts. A clearer picture.')
    st.write('Signed in as **'+st.session_state.username+'**')
    if st.session_state.get('demo_directory') is not None:st.info('Invented demo · temporary workspace')
    page=st.radio('Workspace',['Overview','Statements','Transactions','Receipts & items','Matching','Budgets','Exports','Settings & learning','Model comparison'],key='navigation',label_visibility='collapsed')
    st.divider()
    if st.button('Sign out',width='stretch'):
        temp=st.session_state.get('demo_directory');reset_session()
        if temp is not None:temp.cleanup()
        st.rerun()
if 'flash' in st.session_state:st.success(st.session_state.pop('flash'))
{'Overview':dashboard,'Statements':statements,'Transactions':transactions_page,'Receipts & items':receipts_page,
 'Matching':matching_page,'Budgets':budget_page,'Exports':export_page,'Settings & learning':settings_page,'Model comparison':comparison_page}[page]()
