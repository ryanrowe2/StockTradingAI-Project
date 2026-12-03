"""Local-only historical research application. No brokerage or live-data routes."""
from datetime import date
from functools import lru_cache
from typing import Literal
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from plotly.offline import get_plotlyjs
from . import research

STATIC=research.ROOT/'app/static'
Target=Literal['close_to_close','next_open_to_close']


class Engine:
    mode='engine'
    def overview(self): return research.load_artifact()['overview']
    def tickers(self):
        research.load_artifact()
        return sorted(research.market_history()['Name'].unique().tolist())
    def market(self,ticker):
        research.load_artifact()
        return research.market(ticker)
    def bayesian(self,target): return research.load_artifact()['bayesian'][target]
    def regimes(self): return research.load_artifact()['regimes']
    def strategy(self,bps):
        item=research.load_artifact()['strategy']
        return {**{k:v for k,v in item.items() if k!='scenarios'},**next(s for s in item['scenarios'] if s['bps']==bps)}
    def walk_forward(self,target): return research.load_artifact()['walk_forward'][target]
    def integrity(self):
        p=research.load_artifact()
        return {'source_commit':research.SOURCE_COMMIT,'source_hashes':p['source_hashes'],
                'walk_forward_reexecuted':p['walk_forward_reexecuted'],'data_manifest':research.read_json(research.ROOT/'docs/source_data_manifest.json'),
                'published_ci':'https://github.com/ryanrowe2/StockTradingAI-Project/actions/runs/46095185266'}


@lru_cache(maxsize=1)
def plotly_js(): return get_plotlyjs()


def create_app(provider=None):
    provider=Engine() if provider is None else provider
    api=FastAPI(title='Markov — Quantitative Research Lab',docs_url=None,redoc_url=None,openapi_url=None)
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost','127.0.0.1','[::1]','testserver'])
    api.mount('/static',StaticFiles(directory=STATIC),name='static')
    def call(method,*args):
        try: return getattr(provider,method)(*args)
        except KeyError: raise HTTPException(404,'Historical record not available') from None
        except (RuntimeError,FileNotFoundError,ImportError,ValueError):
            raise HTTPException(503,'Research engine or verified artifact unavailable. See setup instructions.') from None
    @api.middleware('http')
    async def headers(request, call_next):
        response=await call_next(request)
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers['Cache-Control']='no-store'
        response.headers['X-Frame-Options']='DENY'
        response.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        return response
    @api.get('/')
    def index(): return FileResponse(STATIC/'index.html')
    @api.get('/vendor/plotly.js')
    def vendor(): return Response(plotly_js(),media_type='application/javascript')
    @api.get('/api/health')
    def health():
        call('overview')
        return {'status':'ready','mode':provider.mode}
    @api.get('/api/overview')
    def overview(): return {**call('overview'),'mode':provider.mode}
    @api.get('/api/tickers')
    def tickers(): return call('tickers')
    @api.get('/api/market/{ticker}')
    def market(ticker:str, start:date|None=None, end:date|None=None):
        if not ticker.isascii() or not ticker.isalnum() or len(ticker)>10: raise HTTPException(422,'Invalid ticker')
        if start and end and start>end: raise HTTPException(422,'Invalid date range')
        p=call('market',ticker.upper())
        return {**p,'rows':[r for r in p['rows'] if (not start or r['Date'][:10]>=start.isoformat()) and (not end or r['Date'][:10]<=end.isoformat())]}
    @api.get('/api/bayesian')
    def bayesian(target:Target='close_to_close',ticker:str='AAPL'):
        if not ticker.isascii() or not ticker.isalnum() or len(ticker)>10: raise HTTPException(422,'Invalid ticker')
        if ticker.upper() not in call('tickers'): raise HTTPException(404,'Historical symbol not available')
        p=call('bayesian',target)
        return {**p,'rows':[r for r in p.get('rows',[]) if r['Name']==ticker.upper()]}
    @api.get('/api/regimes')
    def regimes(): return call('regimes')
    @api.get('/api/strategy')
    def strategy(bps:int=Query(0)):
        if bps not in research.SLIPPAGE: raise HTTPException(422,'Choose 0, 10 or 25 bps')
        return call('strategy',bps)
    @api.get('/api/walk-forward')
    def walk_forward(target:Target='close_to_close'): return call('walk_forward',target)
    @api.get('/api/integrity')
    def integrity(): return call('integrity')
    return api

app=create_app()
