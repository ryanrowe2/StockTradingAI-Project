# Markov — Quantitative Research Lab

Markov turns the historical price data and three fitted research models into six interactive browser views. Prepare the experiments once, then use the dashboard to explore prices, predictions, regimes and simulated trades.

## Local installation

Use Ubuntu 24.04 / Python 3.12. The research and supplementary application wheels are hash-locked. From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: pip==26.3
python -m pip install --require-hashes -r requirements-repro-py312.txt -r requirements-app.lock.txt
python -m pip check
python -m app.prepare --verify-walk-forward
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Preparation verifies source manifests, fits the original historical models, executes the notebook-equivalent AAPL strategy, checks replay P/L against the original simulator, verifies notebook aggregates, and reruns both full walk-forward experiments including all ten prediction fingerprints. The result is `data/generated/markov_research.json`, an untracked local artifact. The application requires an up-to-date results file. Browser requests do not trigger model fitting. Restart the server after regenerating the artifact.

## Views

| View | Research input |
|---|---|
| Market explorer | `load_data`, `prepare_indicator_history`; display-only filters |
| Bayesian prediction | `chronological_split`, `train_and_select(..., include_predictions=True)`; fitted CPT equivalence |
| Market regimes | `fit_hmm_on_indicators`, `infer_filtered_regimes`; AAPL notebook protocol |
| Strategy replay | `QLearningAgent`, `SimpleTradingEnv`, `contiguous_trading_segments`; 0/10/25 bps |
| Walk-forward | Published aggregate and fold JSON; mandatory full recomputation |
| Data & reproducibility | Dataset references, experimental records and source manifests |

The prediction views show models fitted across the full historical sample; selecting a symbol changes the chart rather than refitting the model. The HMM and Q-learning views explore AAPL. The agent combines the inferred HMM state, binned return, binned RSI and its position to select an action. Trades execute at the next open. Both strategies value open positions at the last close. The HMM’s state numbers identify learned indicator patterns.

## Local API

The dashboard uses JSON endpoints to retrieve prepared results. For example, after setup:

```bash
curl 'http://127.0.0.1:8000/api/overview'
```

The historical engine returns:

```json
{
  "source_rows": 93612,
  "validated_rows": 93435,
  "tickers": 31,
  "excluded_rows": 177,
  "mode": "engine"
}
```

To inspect a specific stock and period, request `/api/market/AAPL?start=2017-12-01&end=2017-12-31`. To compare prediction models, request `/api/bayesian?target=close_to_close&ticker=AAPL`. The latter returns overall test metrics, fitted probability tables and predictions for the selected stock. The strategy endpoint, `/api/strategy?bps=25`, selects the replay with 0.25% adverse execution slippage.

## Validation and security

```sh
python -m pytest tests -q
python -m pytest app/tests -q
python -m scripts.refresh_notebooks --check
```

The certified application uses loopback HTTP, a trusted-host allowlist, strict script CSP, no-store responses and disabled interactive API documentation. Runs locally using the bundled historical dataset. Do not expose this local research service to an untrusted network. The application lock is the exact audited additional Linux wheel set; use the platform-specific research lock for original native research reproduction.

See [certification evidence](certification.md), [original research documentation](original-research-readme.md), [engineering notes](engineering-notes.md), [experiment guide](README_experiments.md), [attribution](../ATTRIBUTION.md) and [dataset provenance](../data/raw/README.md).
