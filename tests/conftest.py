import pytest
from finance.store import Store


@pytest.fixture
def store(tmp_path):return Store(tmp_path/'workspace')


@pytest.fixture
def owner(store):return store.register('savanna_test','a-test-password-123')


@pytest.fixture
def transaction():
    return {'date':'2026-12-03','description':'Example Grocery','merchant':'Example Grocery','amount_cents':-1050,
        'category':'Food & Dining','subcategory':'Groceries','kind':'expense','status':'active','bank':'Test Bank',
        'account':'Checking','currency':'USD','reviewed':True,'notes':''}


@pytest.fixture
def receipt():
    return {'vendor':'Example Grocery','date':'2026-12-03','currency':'USD','total_cents':1050,'tax_cents':50,
        'tip_cents':0,'discount_cents':0,'items':[
        {'name':'Milk','sku':'12345678','product_name':'Milk','quantity':1,'line_cents':600,'category':'Food & Dining'},
        {'name':'Soap','sku':'87654321','product_name':'Soap','quantity':1,'line_cents':400,'category':'Shopping & Supplies'}]}
