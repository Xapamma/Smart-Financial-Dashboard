from pathlib import Path
from streamlit.testing.v1 import AppTest
from finance.store import Store

APP=Path(__file__).resolve().parents[1]/'app.py'


def run_demo(monkeypatch,tmp_path):
    monkeypatch.setenv('FINANCE_DATA_DIR',str(tmp_path/'actual'))
    app=AppTest.from_file(str(APP),default_timeout=30).run()
    assert not app.exception
    app.button(key='demo').click().run()
    assert not app.exception
    return app


def test_demo_all_pages_and_logout(monkeypatch,tmp_path):
    app=run_demo(monkeypatch,tmp_path)
    assert app.metric[0].value=='USD 9,600.00'
    for page in ['Statements','Transactions','Receipts & items','Matching','Budgets','Exports','Settings & learning','Model comparison','Overview']:
        app.radio(key='navigation').set_value(page).run()
        assert not app.exception,page
    # Temporary demo content never enters the real data directory.
    assert Store(tmp_path/'actual').list(app.session_state.owner,'transaction')==[]
    next(b for b in app.button if b.label=='Sign out').click().run()
    assert not app.exception and app.button(key='demo')


def test_real_login_manual_transaction_persists(monkeypatch,tmp_path):
    directory=tmp_path/'actual';monkeypatch.setenv('FINANCE_DATA_DIR',str(directory))
    store=Store(directory);uid=store.register('savanna_test','a-test-password-123')
    app=AppTest.from_file(str(APP),default_timeout=30).run()
    app.text_input(key='login_name').set_value('savanna_test');app.text_input(key='login_password').set_value('a-test-password-123')
    next(b for b in app.button if b.label=='Sign in').click().run();assert not app.exception
    app.radio(key='navigation').set_value('Statements').run()
    app.text_input(key='manual_description').set_value('Example manual purchase')
    next(b for b in app.button if b.label=='Save transaction').click().run()
    assert not app.exception
    rows=store.list(uid,'transaction');assert len(rows)==1 and rows[0]['description']=='Example manual purchase'
    assert rows[0]['amount_cents']==-100


def test_receipt_text_to_review_and_saved_receipt(monkeypatch,tmp_path):
    app=run_demo(monkeypatch,tmp_path);app.radio(key='navigation').set_value('Receipts & items').run()
    app.text_area(key='receipt_text').set_value('Example New Shop\n12/08/2026\nMilk 3.00\nTax 0.15\nTotal 3.15').run()
    next(b for b in app.button if b.label=='Build editable receipt').click().run()
    assert not app.exception
    ack=next(c for c in app.checkbox if c.key.startswith('new_receipt_') and c.key.endswith('_ack'))
    ack.check().run()
    next(b for b in app.button if b.label=='Save receipt').click().run()
    assert not app.exception
    store=Store(app.session_state.demo_directory.name)
    assert len(store.list(app.session_state.owner,'receipt'))==2
    assert 'receipt_draft' not in app.session_state


def test_statement_upload_mapping_and_duplicate_reimport(monkeypatch,tmp_path):
    app=run_demo(monkeypatch,tmp_path);app.radio(key='navigation').set_value('Statements').run()
    payload=b'Date,Description,Amount\n12/08/2026,Test Grocery,-12.34\n'
    app.file_uploader[0].set_value([('example.csv',payload,'text/csv')]).run()
    assert not app.exception
    bank=next(x for x in app.text_input if x.key.startswith('bank_'));bank.set_value('New Bank')
    account=next(x for x in app.text_input if x.key.startswith('account_'));account.set_value('Checking')
    app.run()
    next(b for b in app.button if b.label=='Save statement batch').click().run()
    assert not app.exception
    store=Store(app.session_state.demo_directory.name)
    assert len(store.list(app.session_state.owner,'transaction'))==25
    app.file_uploader[0].set_value([('overlapping.csv',payload,'text/csv')]).run()
    next(x for x in app.text_input if x.key.startswith('bank_')).set_value('New Bank')
    next(x for x in app.text_input if x.key.startswith('account_')).set_value('Checking')
    app.run();next(b for b in app.button if b.label=='Save statement batch').click().run()
    assert not app.exception and len(store.list(app.session_state.owner,'transaction'))==25


def test_transaction_review_and_personal_correction(monkeypatch,tmp_path):
    app=run_demo(monkeypatch,tmp_path);app.radio(key='navigation').set_value('Transactions').run()
    next(s for s in app.selectbox if s.label=='Show').set_value('All').run()
    editor=app.data_editor[0]
    app.session_state[editor.key]={'edited_rows':{2:{'merchant':'My Reviewed Grocery','reviewed':True}},'added_rows':[],'deleted_rows':[]}
    next(b for b in app.button if b.label=='Save transaction changes').click().run()
    assert not app.exception
    store=Store(app.session_state.demo_directory.name);owner=app.session_state.owner
    changed=next(t for t in store.list(owner,'transaction') if t['date']=='2026-10-03')
    assert changed['merchant']=='My Reviewed Grocery'
    assert len(store.list(owner,'rule'))==1
    assert store.list(owner,'rule')[0]['merchant']=='My Reviewed Grocery'


def test_budget_change_and_personal_training(monkeypatch,tmp_path):
    app=run_demo(monkeypatch,tmp_path);app.radio(key='navigation').set_value('Budgets').run()
    app.number_input[0].set_value(450.0)
    next(b for b in app.button if b.label=='Save budget').click().run()
    assert not app.exception
    store=Store(app.session_state.demo_directory.name)
    assert any(b['limit_cents']==45000 for b in store.list(app.session_state.owner,'budget'))
    app.radio(key='navigation').set_value('Settings & learning').run()
    next(b for b in app.button if b.label=='Train / refresh my model').click().run()
    assert not app.exception and app.session_state.model_rows==24
