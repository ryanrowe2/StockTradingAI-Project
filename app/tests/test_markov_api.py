"""API contracts; engine equivalence is an explicit separate certification step."""
from fastapi.testclient import TestClient
import pytest
from app.main import create_app
from app import research

class ContractProvider:
    mode='contract-test'
    def overview(self): return {'source_rows':2,'validated_rows':2,'tickers':1,'excluded_rows':0}
    def tickers(self): return ['TEST']
    def market(self,ticker):
        if ticker!='TEST': raise KeyError(ticker)
        return {'ticker':ticker,'rows':[{'Date':'2017-12-28','Close':1},{'Date':'2017-12-29','Close':2}]}
    def bayesian(self,target): return {'target':target,'rows':[{'Name':'TEST','Trend':1},{'Name':'OTHER','Trend':0}]}
    def regimes(self): return {'rows':[]}
    def strategy(self,bps): return {'bps':bps,'ledger':[]}
    def walk_forward(self,target): return {'target':target,'folds':[]}
    def integrity(self): return {'walk_forward_reexecuted':False}

@pytest.fixture
def client(): return TestClient(create_app(ContractProvider()))

def test_health(client): assert client.get('/api/health').json()=={'status':'ready','mode':'contract-test'}
def test_overview_mode(client): assert client.get('/api/overview').json()['mode']=='contract-test'
def test_market_date_filter(client): assert client.get('/api/market/TEST?start=2017-12-29').json()['rows']==[{'Date':'2017-12-29','Close':2}]
def test_market_case(client): assert client.get('/api/market/test').status_code==200
def test_tickers(client): assert client.get('/api/tickers').json()==['TEST']
def test_invalid_range(client): assert client.get('/api/market/TEST?start=2017-12-29&end=2017-12-28').status_code==422
def test_missing_ticker(client): assert client.get('/api/market/MISSING').status_code==404
def test_invalid_ticker(client): assert client.get('/api/market/!!!').status_code==422
def test_bayesian_filter(client): assert client.get('/api/bayesian?ticker=TEST').json()['rows']==[{'Name':'TEST','Trend':1}]
def test_target_validation(client): assert client.get('/api/bayesian?target=invalid').status_code==422
def test_walk_target_validation(client): assert client.get('/api/walk-forward?target=invalid').status_code==422
@pytest.mark.parametrize('bps',[0,10,25])
def test_scenario(client,bps): assert client.get(f'/api/strategy?bps={bps}').json()['bps']==bps
def test_scenario_validation(client): assert client.get('/api/strategy?bps=99').status_code==422
def test_regimes(client): assert client.get('/api/regimes').status_code==200
def test_integrity(client): assert client.get('/api/integrity').status_code==200
def test_static_and_headers(client):
    r=client.get('/'); assert r.status_code==200 and 'MARKOV' in r.text
    assert r.headers['X-Content-Type-Options']=='nosniff'
    assert "connect-src 'self'" in r.headers['Content-Security-Policy']
def test_plotly_served_locally(client):
    r=client.get('/vendor/plotly.js'); assert r.status_code==200 and 'plotly.js' in r.text[:400]
def test_engine_fails_closed(monkeypatch):
    def missing(): raise FileNotFoundError('Missing certified artifact')
    monkeypatch.setattr(research,'load_artifact',missing)
    client=TestClient(create_app()); assert client.get('/api/health').status_code==503
