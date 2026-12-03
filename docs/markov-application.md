# Markov — Quantitative Research Lab

Proposed local application for the existing historical research engine. The underlying project began as a collaborative UC San Diego research project in 2025. Markov provides an interface to historical experiments; it is not a live market feed, brokerage service, financial recommendation or evidence of profitable trading.

## Reproduction (candidate, not yet certified)

Use the original repository at commit `95e96385c4aa5f9b6b35908055f17fc31ed5638f` and the existing Ubuntu 24.04 / Python 3.12 research environment. Apply the reviewed candidate patch on top of that commit. Do not replace the existing research scripts or lockfiles.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-repro-py312.txt
# Generate and review requirements-app.lock.txt using the review lock generator first.
python -m pip install --require-hashes -r requirements-repro-py312.txt -r requirements-app.lock.txt
python -m pip check
python -m app.prepare --verify-walk-forward
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The preparation command verifies source manifests, fits the existing historical models, executes the notebook-equivalent AAPL strategy, checks replay P/L against the engine, verifies certified notebook aggregates, and reruns the full walk-forward study including all prediction fingerprints. It produces `data/generated/markov_research.json`, which is local generated data and must not be committed without review. A missing/stale artifact fails closed. The browser does not trigger model fitting. Restart the server after regenerating artifacts.

## Views

| View | Research input |
|---|---|
| Market explorer | `load_data`, `prepare_indicator_history`; display-only filters |
| Bayesian prediction | `chronological_split`, `train_and_select(..., include_predictions=True)` |
| Market regimes | `fit_hmm_on_indicators`, `infer_filtered_regimes`; AAPL notebook protocol |
| Strategy replay | `QLearningAgent`, `SimpleTradingEnv`, `contiguous_trading_segments`; 0/10/25 bps |
| Walk-forward | Published aggregate and fold JSON; mandatory full recomputation |
| Research integrity | Existing source manifests, base CI evidence and preparation hashes |

The Bayesian and walk-forward target selectors retain the original full-market partition protocol. The ticker selector filters displayed holdout predictions, not training. The HMM and Q-learning pages deliberately retain the certified AAPL experiment. The terminal one-share P/L is marked to market, not an assumed liquidation. The comparator starts at each eligible segment's next open. Do not interpret statistical HMM state identifiers as bull/bear labels.

## Candidate validation

Run original CI exactly as before. Run the application contract tests separately in an environment containing FastAPI, Plotly, pytest and httpx. Before release, verify compatibility and hash-lock application dependencies without replacing the research locks. Complete the full engine integration tests, actual per-observation replay validation, browser HTTP/CSP tests and final captures on the original repository. The review screenshot harness is intentionally excluded from the publication patch. Do not publish preview captures or treat them as certified application screenshots.

## Provenance

Preserve the existing MIT software license and all historic team contribution references. Historical CSVs are excluded from that license. See `data/raw/README.md`, `docs/source_data_manifest.json`, `docs/upstream_source_manifest.json` and `docs/README_experiments.md`. Review new frontend dependency notices and applicable licenses before publication.
