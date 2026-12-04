# Markov — Probabilistic Stock Trading AI

**An interactive quantitative research laboratory for historical equity modeling, causal market-regime inference, and frozen-policy trading experiments.**

Originating in a collaborative 2025 UC San Diego project, my recorded contributions include technical indicators, Gaussian HMM integration, the Q-learning agent and the HMM/RL notebook. [Attribution and original commit evidence](ATTRIBUTION.md).

[Run locally](#run-locally) · [Research results](#historical-research-results) · [Reproduce the experiments](#reproduce-the-original-research)

[![Research and application certification](https://github.com/ryanrowe2/StockTradingAI-Project/actions/workflows/markov-certification.yml/badge.svg?branch=markov-certification-v2)](https://github.com/ryanrowe2/StockTradingAI-Project/actions/runs/47219527770)

![Markov market explorer running the verified historical research engine](docs/screenshots/markov-market-explorer.png)

*Authentic Chromium capture from the certified full-engine application. Historical research, not live trading.*

## Project at a glance

| Research coverage | Reproducibility | Application |
| --- | --- | --- |
| 93,612 source rows; 93,435 validated bars | 555 original regression tests across five environments | Six interactive research views |
| 31 historical equities, 2006–2017 | 90.3% branch-aware coverage; six module floors | Python, FastAPI, Plotly, HTML/CSS/JavaScript |
| Bayesian networks, Gaussian HMM, Q-learning | Three reproduced notebooks; ten exact prediction fingerprints | Local-only HTTP service; responsive browser interface |

Markov exposes the original collaborative UC San Diego research engine through a reproducible, local research interface. Preparation fits the historical models offline, verifies the original experimental evidence, and produces a local research artifact. The interface reads that artifact and the verified source data.

## Interactive application

| View | Explore |
| --- | --- |
| Market explorer | Select a historical symbol and date window; inspect OHLC, volume, moving averages, Bollinger bands, RSI, MACD, ATR and session gaps. |
| [Bayesian prediction](docs/screenshots/markov-bayesian.png) | Compare two chronological prediction targets, held-out predictions, directed edges, quantile bins and fitted conditional probability tables. |
| [Market regimes](docs/screenshots/markov-regimes.png) | Inspect training-only Gaussian HMM transition probabilities, state counts and causal forward-filtered AAPL regimes. |
| [Strategy replay](docs/screenshots/markov-strategy-replay.png) | Compare a frozen Q-learning policy with next-open buy-and-hold, execution sensitivity, marked-to-market P/L and the trade ledger. |
| [Walk-forward research](docs/screenshots/markov-research-validation.png) | Inspect five expanding chronological windows per target, accuracy, paired block-bootstrap uncertainty and exact prediction fingerprints. |
| Research integrity | Review source-file provenance, model preparation hashes and published verification records. |

<table>
<tr><td width="50%"><img src="docs/screenshots/markov-regimes.png" alt="Actual full-engine HMM regime view"></td><td width="50%"><img src="docs/screenshots/markov-research-validation.png" alt="Actual full-engine walk-forward research view"></td></tr>
</table>

[Bayesian model inspector](docs/screenshots/markov-bayesian.png) · [Strategy replay](docs/screenshots/markov-strategy-replay.png) · [390-pixel mobile application capture](docs/screenshots/markov-mobile.png)

## Historical research results

The close-to-close chronological holdout contains 18,494 test observations. Accuracy and AUC do not establish an executable trading advantage.

| Close-to-close model | Holdout accuracy | ROC AUC |
| --- | ---: | ---: |
| Training-majority benchmark | 52.09% | — |
| Baseline Bayesian network | 51.72% | 0.510742 |
| Enhanced Bayesian network | 50.96% | 0.506166 |

The full walk-forward study uses five expanding windows for each prediction target and 46,162 pooled held-out observations per target.

| Target | Majority | Baseline | Enhanced |
| --- | ---: | ---: | ---: |
| Close-to-close | 51.6680% | 51.9562% | 51.6875% |
| Next-open-to-close | 51.3994% | 51.6745% | 51.3019% |

All four paired 95% date-block bootstrap accuracy-lift intervals include zero. See the [published aggregate results](docs/expected_walk_forward.json) and [fold-level evidence](docs/expected_walk_forward_folds.json).

![Authentic strategy-replay view with historical execution sensitivity and frozen-policy ledger](docs/screenshots/markov-strategy-replay.png)

The historical AAPL Q-learning experiment uses one-share units, transaction fees, adverse execution slippage and a next-open buy-and-hold comparator.

| Slippage | Frozen policy P/L | Buy-and-hold P/L |
| --- | ---: | ---: |
| 0 bps | **+$29.10** | **+$53.07** |
| 10 bps | $18.95 | $52.96 |
| 25 bps | $3.71 | $52.78 |

The policy underperformed its comparator in each certified scenario. HMM state numbers are unlabeled statistical identifiers, not predefined bull or bear regimes.

## Architecture

```mermaid
flowchart TD
    A[Verified historical CSVs] --> B[Original research scripts]
    B --> C[Chronological Bayesian models]
    B --> D[Causal Gaussian HMM]
    B --> E[Frozen Q-learning replay]
    B --> F[Full walk-forward evaluation]
    C --> G[Verified offline preparation]
    D --> G
    E --> G
    F --> G
    G --> H[Local research artifact]
    A --> I[FastAPI historical API]
    H --> I
    I --> J[Responsive Plotly browser interface]
```

The original computational modules remain in [scripts/](scripts/). The new [app/](app/) adapters verify source manifests, reproduce both full walk-forward experiments, enforce numerical equivalence, and serve a local interface. No browser request triggers model fitting. The source and original experimental details are preserved in the [archived technical README](docs/original-research-readme.md).

## Run locally

Use Ubuntu 24.04 and Python 3.12, the certified full-engine environment. Git and Python's `venv` module are required. The historical dataset is bundled; no separate dataset download or account is required.

Clone the repository and enter its root:

```bash
git clone --branch Milestone3 https://github.com/ryanrowe2/StockTradingAI-Project.git
cd StockTradingAI-Project
```

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: pip==26.3
python -m pip install --require-hashes -r requirements-repro-py312.txt -r requirements-app.lock.txt
python -m pip check
python -m app.prepare --verify-walk-forward
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Initial preparation performs the full historical research computation and may take several minutes. The generated artifact is local; the app rejects a missing or stale artifact. Restart the server after preparing fresh evidence. See [application documentation](docs/markov-application.md) for details.

## Engineering and verification

[Final certification run #47219527770](https://github.com/ryanrowe2/StockTradingAI-Project/actions/runs/47219527770) independently passed all five environments: Linux Python 3.10, 3.11 and 3.12, Windows Server 2025 and macOS 15.

- 2,775 original regression passes; 25 application contract and hardening tests.
- 90.3% branch-aware coverage with six enforced module-specific floors.
- Three notebook reproductions, two full walk-forward experiments and ten exact prediction fingerprints.
- Zero known vulnerabilities in the audited 99-package Linux application environment on December 3, 2026.
- Strict local-host policy, CSP, no-store responses and no live-market or brokerage routes.
- All six application views tested over real loopback HTTP in Chromium; twelve responsive geometry assertions passed with zero document-width overflow.

See [certification evidence and screenshot provenance](docs/certification.md), [release SHA-256 manifest](RELEASE-SHA256SUMS.txt), [application lock](requirements-app.lock.txt), and [original engineering notes](docs/engineering-notes.md).

## Reproduce the original research

The academic experiments, notebook outputs and historical technical documentation remain available.

```bash
python -m scripts.verify_source_data
python -m scripts.verify_upstream_source
python -m scripts.refresh_notebooks --check
python -m scripts.walk_forward_evaluation
python -m pytest tests -q
python -m pytest app/tests -q
```

See the [experiment guide](docs/README_experiments.md), [archived original README](docs/original-research-readme.md), [EDA notebook](notebooks/EDA_Preprocessing.ipynb), [Bayesian modeling notebook](notebooks/Model_Training_Evaluation.ipynb), and [HMM/RL notebook](notebooks/HMM_and_RL_Experiments.ipynb).

## Repository structure

| Path | Purpose |
| --- | --- |
| `scripts/` | Original data processing, model fitting, simulation and reproducibility tools |
| `notebooks/` | Original academic exploration and experimental outputs |
| `tests/` | Original research regression suite |
| `app/` | Historical API, preparation adapters, browser interface and application tests |
| `data/raw/` | Historical source data and provenance |
| `docs/` | Technical documentation, certified evidence and authentic captures |
| `requirements-repro-*.txt` | Environment-specific hash-locked research dependencies |
| `requirements-app.lock.txt` | Additional audited Linux application wheels |

## Limitations

This is historical research software, not a live-data feed, brokerage service or financial recommendation. It does not demonstrate a statistically established predictive edge. The strategy simulator uses simplified one-share position sizing and illustrative costs and slippage, without liquidity constraints. The full application is certified in the specified Linux/Python environment; native Windows and macOS certification covers the research engine.

## Attribution and license

The underlying project began as a collaborative UC San Diego research project in 2025. Ryan Rowe's recorded original contributions include technical indicators, Gaussian HMM integration, the Q-learning agent and the HMM/RL notebook. Original team contributions and rights are retained in Git history and the [attribution record](ATTRIBUTION.md).

Software: [MIT](LICENSE). Historical data: [dataset provenance and third-party terms](data/raw/README.md). Third-party dependencies retain their respective licenses.
