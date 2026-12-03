# Markov — Quantitative Research Lab

Markov exposes the original historical research engine through six interactive local research views. The project began as collaborative UC San Diego research in 2025. The interface is not a live market feed, brokerage service, financial recommendation or evidence of profitable trading.

## Certified local installation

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

Open `http://127.0.0.1:8000`. Preparation verifies source manifests, fits the original historical models, executes the notebook-equivalent AAPL strategy, checks replay P/L against the original simulator, verifies notebook aggregates, and reruns both full walk-forward experiments including all ten prediction fingerprints. The result is `data/generated/markov_research.json`, an untracked local artifact. A missing or stale artifact fails closed. Browser requests do not trigger model fitting. Restart the server after regenerating the artifact.

## Views

| View | Research input |
|---|---|
| Market explorer | `load_data`, `prepare_indicator_history`; display-only filters |
| Bayesian prediction | `chronological_split`, `train_and_select(..., include_predictions=True)`; fitted CPT equivalence |
| Market regimes | `fit_hmm_on_indicators`, `infer_filtered_regimes`; AAPL notebook protocol |
| Strategy replay | `QLearningAgent`, `SimpleTradingEnv`, `contiguous_trading_segments`; 0/10/25 bps |
| Walk-forward | Published aggregate and fold JSON; mandatory full recomputation |
| Research integrity | Existing source manifests, base CI evidence and preparation hashes |

Bayesian and walk-forward selectors preserve the full-market chronological partition protocol. The symbol selector filters displayed predictions, not training. HMM and Q-learning deliberately retain the certified AAPL experiment. Terminal one-share P/L is marked to market, not assumed liquidation. The comparator starts at each eligible segment's next open. Statistical HMM state identifiers are not predefined bull/bear classes.

## Validation and security

```sh
python -m pytest tests -q
python -m pytest app/tests -q
python -m scripts.refresh_notebooks --check
```

The certified application uses loopback HTTP, a trusted-host allowlist, strict script CSP, no-store responses and disabled interactive API documentation. No account, live feed, order execution or remote service is required. Do not expose this local research service to an untrusted network. The application lock is the exact audited additional Linux wheel set; use the platform-specific research lock for original native research reproduction.

See [certification evidence](certification.md), [original research documentation](original-research-readme.md), [engineering notes](engineering-notes.md), [experiment guide](README_experiments.md), [attribution](../ATTRIBUTION.md) and [dataset provenance](../data/raw/README.md).
