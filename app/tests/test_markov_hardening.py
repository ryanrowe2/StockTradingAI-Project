from copy import deepcopy
from pathlib import Path
import json
import pytest
from fastapi.testclient import TestClient
from app import research
from app.main import create_app
from app.tests.test_markov_api import ContractProvider

@pytest.fixture
def client():
    return TestClient(create_app(ContractProvider()))

def test_host_rebinding_rejected(client):
    assert client.get('/api/health',headers={'host':'external.invalid'}).status_code==400

def test_private_response_and_csp(client):
    r=client.get('/')
    assert r.headers['Cache-Control']=='no-store'
    assert r.headers['X-Frame-Options']=='DENY'
    assert "frame-ancestors 'none'" in r.headers['Content-Security-Policy']
    assert client.get('/openapi.json').status_code==404
    assert client.post('/api/health').status_code==405

def test_bayesian_invalid_tickers(client):
    assert client.get('/api/bayesian',params={'ticker':'<script>'}).status_code==422
    assert client.get('/api/bayesian',params={'ticker':'UNKNOWN'}).status_code==404

def test_artifact_rechecked_and_rejects_stale(tmp_path, monkeypatch):
    artifact=tmp_path/'artifact.json'
    monkeypatch.setattr(research,'ARTIFACT',artifact)
    monkeypatch.setattr(research,'provenance',lambda:{'input':'a'})
    monkeypatch.setattr(research,'assert_certified',lambda p:None)
    payload={'schema':2,'source_hashes':{'input':'a'},'walk_forward_reexecuted':True}
    artifact.write_text(json.dumps(payload))
    assert research.load_artifact()==payload
    payload['source_hashes']['input']='b'
    artifact.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError): research.load_artifact()
    payload['source_hashes']['input']='a';payload['walk_forward_reexecuted']=False
    artifact.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError): research.load_artifact()

def test_engine_missing_artifact_blocks_market(monkeypatch):
    def missing(): raise FileNotFoundError('missing')
    monkeypatch.setattr(research,'load_artifact',missing)
    client=TestClient(create_app())
    assert client.get('/api/market/AAPL').status_code==503
    assert client.get('/api/tickers').status_code==503
