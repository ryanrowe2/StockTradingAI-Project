"""Markov adapters. Numerical models remain in the original scripts package."""
from __future__ import annotations
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ('close_to_close', 'next_open_to_close')
SLIPPAGE = (0, 10, 25)
SOURCE_COMMIT = '95e96385c4aa5f9b6b35908055f17fc31ed5638f'
ARTIFACT = ROOT / 'data/generated/markov_research.json'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    paths = sorted((ROOT / 'scripts').glob('*.py')) + [
        ROOT / 'data/raw/all_stocks_2006-01-01_to_2018-01-01.csv',
        ROOT / 'docs/expected_walk_forward.json', ROOT / 'docs/expected_walk_forward_folds.json',
        ROOT / 'docs/source_data_manifest.json', ROOT / 'docs/upstream_source_manifest.json',
        ROOT / 'requirements-repro-py312.txt', ROOT / 'requirements-app.txt',
        ROOT / 'requirements-app.lock.txt',
        Path(__file__), ROOT / 'app/prepare.py',
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def records(frame, columns=None):
    """Use pandas JSON serialization to preserve nulls, not NaN or Infinity."""
    return json.loads((frame if columns is None else frame[list(columns)]).to_json(
        orient='records', date_format='iso', date_unit='s', double_precision=15))


@lru_cache(maxsize=1)
def market_history():
    from scripts.data_processing import load_data, prepare_indicator_history, DEFAULT_RAW_DATA
    raw = load_data(DEFAULT_RAW_DATA)
    return prepare_indicator_history(raw, verified_datetime_dates=True)


def market(ticker):
    history = market_history()
    subset = history.loc[history['Name'] == ticker].sort_values('Date')
    if subset.empty:
        raise KeyError(ticker)
    cols = ('Date','Open','High','Low','Close','Volume','Session_Number','MA_20','RSI_14','MACD','MACD_Signal','ATR','BB_Upper','BB_Lower','Return')
    return {'ticker': ticker, 'rows': records(subset, cols), 'source': 'validated research-engine history'}


def bayesian(target):
    from scripts.data_processing import load_data, prepare_features, DEFAULT_RAW_DATA
    from scripts.model_training import (chronological_split, train_and_select, BASELINE_FEATURES, ENHANCED_FEATURES)
    data = load_data(DEFAULT_RAW_DATA)
    split = chronological_split(prepare_features(data, target=target, verified_datetime_dates=True))
    base = train_and_select(split, BASELINE_FEATURES, 4, include_predictions=True)
    enhanced = train_and_select(split, ENHANCED_FEATURES, 4, include_predictions=True)
    base['inspection'] = inspect_network(split, BASELINE_FEATURES, base)
    enhanced['inspection'] = inspect_network(split, ENHANCED_FEATURES, enhanced)
    test = split.test[['Date','Name','Target_Date','Trend']].copy()
    test['baseline_probability'] = base.pop('test_probabilities')
    test['enhanced_probability'] = enhanced.pop('test_probabilities')
    majority = int(split.train['Trend'].mean() >= .5)
    return {'target':target,'majority_accuracy':float((test['Trend']==majority).mean()),
            'baseline':base,'enhanced':enhanced,'rows':records(test),
            'observations':{k:len(getattr(split,k)) for k in ('train','validation','test')},
            'train_end':split.train_end.date().isoformat(), 'validation_end':split.validation_end.date().isoformat()}



def inspect_network(split, features, result):
    """Refit with the selected prior and compare every holdout probability before exposing CPTs."""
    import numpy as np
    import pandas as pd
    from scripts.model_training import QuantileBinner, fit_network, predict_up_probability
    combined = pd.concat([split.train, split.validation], ignore_index=True)
    binner = QuantileBinner(result['num_bins']).fit(combined, features)
    discrete = binner.transform(combined, features)
    discrete['Trend'] = combined['Trend'].to_numpy()
    model = fit_network(discrete, features, result['num_bins'], result['equivalent_sample_size'])
    probability = predict_up_probability(model, binner.transform(split.test, features))
    if not np.array_equal(probability, result['test_probabilities']):
        raise RuntimeError('CPT refit disagrees with original holdout probabilities')
    cpd = model.get_cpds('Trend')
    parents = list(cpd.variables[1:])
    from itertools import product
    rows = []
    for indices in product(*(range(len(cpd.state_names[k])) for k in parents)):
        states = {k: int(cpd.state_names[k][i]) for k,i in zip(parents, indices, strict=True)}
        up = float(cpd.values[(cpd.state_names['Trend'].index(1), *indices)])
        down = float(cpd.values[(cpd.state_names['Trend'].index(0), *indices)])
        if not (math.isfinite(up) and math.isfinite(down) and 0 <= up <= 1 and 0 <= down <= 1 and math.isclose(up+down, 1, abs_tol=1e-12)):
            raise RuntimeError('Invalid conditional probability table')
        rows.append({'states': states, 'up': up, 'down': down})
    return {'parents': parents, 'edges': [list(x) for x in model.edges()],
            'quantile_edges': {k: binner.edges[k].tolist() for k in features}, 'cpt': rows}

def hmm_and_strategy():
    """Orchestrate the published AAPL notebook protocol, without redefining any model."""
    from scripts.data_processing import load_data, prepare_features, prepare_indicator_history, DEFAULT_RAW_DATA
    from scripts.model_training import chronological_split, QuantileBinner
    from scripts.hmm_integration import fit_hmm_on_indicators, infer_filtered_regimes
    from scripts.rl_agent import QLearningAgent, SimpleTradingEnv, contiguous_trading_segments
    raw = load_data(DEFAULT_RAW_DATA)
    split = chronological_split(prepare_features(raw, verified_datetime_dates=True))
    indicators = ('MA_20','RSI_14','MACD')
    hist = prepare_indicator_history(raw.loc[raw['Name']=='AAPL'], verified_datetime_dates=True)
    first = hist[list(indicators)].notna().all(axis=1).idxmax()
    hist = hist.loc[first:].copy()
    training = hist.loc[hist['Date']<=split.train_end].dropna(subset=list(indicators)).copy()
    model, _ = fit_hmm_on_indicators(training,n_components=3)
    regimes = infer_filtered_regimes(model,hist)
    valid = regimes[list((*indicators,'Return'))].notna().all(axis=1)
    train = regimes.loc[regimes['Date'].isin(split.train.loc[split.train['Name']=='AAPL','Date']) & valid].copy()
    test = regimes.loc[(regimes['Date']>split.validation_end)&valid].copy()
    regime_result = {'ticker':'AAPL','rows':records(regimes,('Date','Close','Market_Regime')),
                     'train_counts':{str(k):int(v) for k,v in train['Market_Regime'].value_counts().items()},
                     'test_counts':{str(k):int(v) for k,v in test['Market_Regime'].value_counts().items()},
                     'transition_matrix':model.transmat_.tolist(), 'train_end':split.train_end.date().isoformat(),
                     'validation_end':split.validation_end.date().isoformat()}
    state_features=('Return','RSI_14')
    binner=QuantileBinner(3).fit(train,state_features)
    state_columns=('Return_binned','RSI_14_binned','Market_Regime')
    def rl_frame(data):
        frame=data.copy()
        bins=binner.transform(frame,state_features)
        for col in state_features:
            frame[f'{col}_binned']=bins[col].to_numpy()
        return frame
    agent=QLearningAgent(alpha=.1,gamma=.95,epsilon=.1,seed=42)
    train_envs=[SimpleTradingEnv(group,transaction_cost=.001,state_columns=state_columns)
                for group in contiguous_trading_segments(rl_frame(train))]
    rewards=[sum(agent.simulate_episode(env) for env in train_envs) for _ in range(75)]
    segments=contiguous_trading_segments(rl_frame(test))
    if not segments:
        raise ValueError('No eligible holdout episodes')
    before={k:dict(v) for k,v in agent.q_table.items()}
    scenarios=[]
    for bps in SLIPPAGE:
        envs=[SimpleTradingEnv(g,transaction_cost=.001,slippage_bps=bps,state_columns=state_columns) for g in segments]
        expected=sum(agent.simulate_episode(env,train=False) for env in envs)
        ledger=[]; metrics=[]; comparator=0.; total=0.
        for episode,(group,env) in enumerate(zip(segments,envs,strict=True),1):
            state=env.reset()
            entry=float(group['Open'].iloc[1])*(1+bps/10000)*(1+.001)
            while not env.done:
                decision=env.data.iloc[env.index]
                action=agent.choose_action(state,explore=False)
                state,reward,_,info=env.step(action)
                fill=env.data.iloc[env.index]
                benchmark=float(fill['Close'])-entry
                ledger.append({'episode':episode,'decision_date':decision['Date'].date().isoformat(),
                    'date':fill['Date'].date().isoformat(),'action':action,'position':int(info['position']),
                    'execution_price':float(info['execution_price']),'fee':float(info['fee']),
                    'slippage_cost':float(info['slippage_cost']),'reward':float(reward),
                    'policy_pnl':total+env.total_pnl,'comparator_pnl':comparator+benchmark})
            total+=env.total_pnl; comparator+=float(group['Close'].iloc[-1])-entry
            metrics.append(env.episode_metrics())
        if not math.isclose(total,expected,rel_tol=0,abs_tol=1e-9) or before!=agent.q_table:
            raise RuntimeError('Replay diverged from the frozen engine policy')
        scenarios.append({'bps':bps,'policy_pnl':total,'comparator_pnl':comparator,
            'drawdown':max(m['max_drawdown_dollars'] for m in metrics), 'trades':sum(m['trades'] for m in metrics),
            'fees':sum(m['fees_dollars'] for m in metrics),'ledger':ledger})
    return regime_result, {'ticker':'AAPL','scenarios':scenarios,'training_rewards':rewards,
                           'train_end':split.train_end.date().isoformat(),'validation_end':split.validation_end.date().isoformat()}


def walk_forward(verify=False):
    expected=read_json(ROOT/'docs/expected_walk_forward.json')
    folds=read_json(ROOT/'docs/expected_walk_forward_folds.json')
    if verify:
        from scripts.walk_forward_evaluation import walk_forward_experiment
        for target in TARGETS:
            actual=walk_forward_experiment(target=target,folds=5,bootstrap_samples=1000)
            comparable={'target':target,'majority_accuracy':actual['majority_accuracy'],
                'baseline_accuracy':actual['baseline']['accuracy'],'enhanced_accuracy':actual['enhanced']['accuracy'],
                'baseline_interval':actual['accuracy_lift_over_majority_95pct_block_intervals']['baseline'],
                'enhanced_interval':actual['accuracy_lift_over_majority_95pct_block_intervals']['enhanced'],
                'holdout_observations':actual['holdout_observations']}
            if comparable.keys()!=expected[target].keys():
                raise RuntimeError('Unexpected walk-forward fields')
            for k,val in comparable.items():
                ref=expected[target][k]
                if isinstance(val,list):
                    ok=len(val)==len(ref) and all(math.isclose(a,b,rel_tol=0,abs_tol=1e-10) for a,b in zip(val,ref))
                elif isinstance(val,float):
                    ok=math.isclose(val,ref,rel_tol=0,abs_tol=1e-10)
                else: ok=val==ref
                if not ok: raise RuntimeError(f'Walk-forward drift: {target}/{k}')
            if actual['folds']!=folds[target]:
                raise RuntimeError(f'Fold metrics or fingerprints changed: {target}')
    return {t:{**expected[t],'folds':folds[t]} for t in TARGETS}


def build(verify_walk=True):
    from scripts.verify_source_data import calculate_manifest, MANIFEST
    from scripts.verify_upstream_source import main as verify_upstream
    initial_hashes = provenance()
    if not verify_walk:
        raise RuntimeError('Full walk-forward verification is required for an engine artifact')
    if calculate_manifest()!=read_json(MANIFEST):
        raise RuntimeError('Historical source manifest mismatch')
    verify_upstream()
    history=market_history()
    bayes={t:bayesian(t) for t in TARGETS}
    regimes,strategy=hmm_and_strategy()
    payload={'schema':2,'source_hashes':initial_hashes,'bayesian':bayes,'regimes':regimes,'strategy':strategy,
             'walk_forward':walk_forward(verify_walk),'walk_forward_reexecuted':verify_walk,
             'overview':{'source_rows':93612,'validated_rows':len(history),'tickers':int(history['Name'].nunique()),'excluded_rows':93612-len(history)}}
    assert_certified(payload)
    if provenance() != initial_hashes:
        raise RuntimeError('Research inputs changed during preparation')
    return payload


def assert_certified(payload):
    o=payload['overview']
    if (o['validated_rows'],o['tickers'],o['excluded_rows'])!=(93435,31,177):
        raise RuntimeError('Published dataset counts changed')
    b=payload['bayesian']['close_to_close']
    if b['observations']!={'train':55202,'validation':18526,'test':18494} or b['train_end']!='2013-03-28' or b['validation_end']!='2015-08-13':
        raise RuntimeError('Published Bayesian partitions changed')
    checks=[(b['majority_accuracy'],.5209,4),(b['baseline']['test']['accuracy'],.517195,6),
            (b['enhanced']['test']['accuracy'],.509625,6),(b['baseline']['test']['roc_auc'],.510742,6),
            (b['enhanced']['test']['roc_auc'],.506166,6)]
    if any(round(a,d)!=expected for a,expected,d in checks):
        raise RuntimeError('Published Bayesian notebook precision changed')
    if payload['regimes']['train_counts']!={'0':430,'1':574,'2':759} or payload['regimes']['test_counts']!={'0':132,'1':166,'2':302}:
        raise RuntimeError('Published HMM counts changed')
    expected=[(0,29.10,53.07,14.48,81,10.16),(10,18.95,52.96,19.27,81,10.16),(25,3.71,52.78,26.82,81,10.16)]
    observed=[(s['bps'],round(s['policy_pnl'],2),round(s['comparator_pnl'],2),round(s['drawdown'],2),s['trades'],round(s['fees'],2)) for s in payload['strategy']['scenarios']]
    if observed!=expected: raise RuntimeError('Published strategy sensitivity changed')


def load_artifact():
    p=read_json(ARTIFACT)
    if p.get('schema')!=2 or p.get('walk_forward_reexecuted') is not True or p.get('source_hashes')!=provenance():
        raise RuntimeError('Research artifact missing or stale; run python -m app.prepare')
    assert_certified(p)
    return p
