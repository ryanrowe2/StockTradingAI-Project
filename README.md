# Markov — Probabilistic Stock Trading AI

Markov is an interactive quantitative research platform for studying historical stock prices with Bayesian networks, Gaussian hidden Markov models and reinforcement learning. It brings three related questions into one application: can recent price behavior predict the next move, can statistical models identify recurring market states, and can a trading agent learn to act on those signals?

[Run locally](#run-locally) · [Research methods](#research-methods) · [Experimental results](#experimental-results)

![Markov market explorer showing AAPL price history and technical indicators](docs/screenshots/markov-market-explorer.png)

## Interactive application

The application covers 31 historical equities from 2006–2017. It includes 93,435 usable daily price bars and six views for exploring the data, the fitted models and their results.

| View | What you can explore |
| --- | --- |
| Market explorer | Daily prices, volume, moving averages, Bollinger bands, RSI, MACD and average true range. |
| [Bayesian prediction](docs/screenshots/markov-bayesian.png) | Estimated probabilities of upward price movements, model comparisons and the probability tables behind each prediction. |
| [Market regimes](docs/screenshots/markov-regimes.png) | Three inferred AAPL market states, their transition probabilities and their distribution over time. |
| [Strategy replay](docs/screenshots/markov-strategy-replay.png) | A Q-learning strategy's trades, profit and loss, and performance against buy-and-hold at different execution costs. |
| [Walk-forward research](docs/screenshots/markov-research-validation.png) | Prediction accuracy across five successive test periods and uncertainty in the improvement over a simple benchmark. |
| Data & reproducibility | Dataset details, source references and experimental records. |

## Research methods

### Bayesian networks — predicting direction

The models estimate the probability of an upward move using recent price behavior. The baseline uses daily return, intraday return and daily price range. The enhanced model adds MACD divided by closing price, a measure of momentum that is comparable across stocks.

Each feature is assigned to a quantile bin. A conditional probability table then describes how often the target moves up or down given that combination of feature bins, with a Bayesian prior smoothing the estimates.

For a concrete example from the fitted close-to-close baseline, the lowest bins of all three features correspond to a daily return below roughly −0.75%, intraday return below −0.67% and a daily range below 1.18% of the opening price. The associated conditional probability table gives a 54.28% probability of an upward move and 45.72% for down or unchanged. These are the model's fitted probabilities for that combination, not an individual stock's realized result.

Two targets are evaluated: movement from today's close to the next session's close, and movement from the next session's open to its close. The latter isolates price movement after the assumed execution time.

![Bayesian predictions and conditional probability tables](docs/screenshots/markov-bayesian.png)

### Gaussian hidden Markov model — discovering market states

The Gaussian HMM learns three recurring statistical states from AAPL's moving average, RSI and MACD. Each state has its own distribution of indicator values; a transition matrix describes how likely the model is to remain in a state or move to another.

The model is fitted using the training period. As each subsequent day's indicators become available, forward filtering updates the estimated state using only observations available through that day. State numbers identify learned statistical patterns rather than predefined bull or bear markets.

In the historical AAPL test, 302 of the 600 complete test observations belong to state 2. The distribution chart summarizes those assignments, while the transition matrix describes the fitted probabilities of changing state between adjacent sessions.

![Inferred AAPL regimes and transition probabilities](docs/screenshots/markov-regimes.png)

### Q-learning — choosing trading actions

The trading agent combines binned daily return, binned RSI, the inferred HMM state and its current position. It learns a table of expected rewards for buying, selling or holding across 75 training passes. During the historical test period the learned policy is fixed.

For example, after a daily close the agent might observe a positive return bin, an RSI bin, inferred state 1 and a flat position. It compares the learned values of its legal actions, then chooses one. If it buys, the trade executes at the next market open, with the applicable fee and slippage. The next close determines the intraday change in the value of that share. This example illustrates the decision process; the actual action depends on the learned Q-table.

The historical test compares the strategy with buying and holding one share under the same execution assumptions.

![Historical strategy replay and trade history](docs/screenshots/markov-strategy-replay.png)

### Walk-forward evaluation — testing generalization

Five expanding training and validation windows are followed by separate, later test periods for each prediction target. This evaluates how well the models generalize through time. Resampling blocks of trading dates estimates the uncertainty of each model's accuracy improvement over the majority-direction benchmark while preserving groups of observations from the same market periods.

![Walk-forward evaluation and confidence intervals](docs/screenshots/markov-research-validation.png)

## Experimental results

### Price-direction prediction

The close-to-close holdout contains 18,494 test observations across the 31 equities.

| Model | Accuracy | ROC AUC |
| --- | ---: | ---: |
| Majority-direction benchmark | 52.09% | — |
| Baseline Bayesian network | 51.72% | 0.510742 |
| Enhanced Bayesian network | 50.96% | 0.506166 |

The benchmark always predicts the most frequent direction in the training data. Both Bayesian models fall slightly below it on this test, and their ROC AUC values are close to 0.5.

Across five walk-forward test periods, each target has 46,162 held-out observations.

| Target | Majority | Baseline | Enhanced |
| --- | ---: | ---: | ---: |
| Close-to-close | 51.6680% | 51.9562% | 51.6875% |
| Next-open-to-close | 51.3994% | 51.6745% | 51.3019% |

The baseline shows small improvements in pooled accuracy, but all four paired 95% date-block bootstrap intervals include zero. The experiments therefore do not establish a statistically significant predictive improvement over the benchmark. [Aggregate results](docs/expected_walk_forward.json) · [Individual test periods](docs/expected_walk_forward_folds.json).

### Historical trading strategy

The AAPL experiment measures dollar profit and loss for a one-share position, including transaction fees and the selected adverse execution slippage.

| Slippage | Q-learning P/L | Buy-and-hold P/L |
| --- | ---: | ---: |
| 0 bps | **+$29.10** | **+$53.07** |
| 10 bps | +$18.95 | +$52.96 |
| 25 bps | +$3.71 | +$52.78 |

At 25 basis points (0.25%) of adverse slippage per execution, the agent's profit falls to $3.71. Buy-and-hold performs better in all three scenarios. The agent makes 81 trades in each scenario. The comparison illustrates how trading frequency and execution costs can affect a learned strategy.

## System architecture

```mermaid
flowchart TD
    A[Historical OHLCV data] --> B[Daily features and technical indicators]
    B --> C[Bayesian networks]
    B --> D[Gaussian HMM on AAPL]
    B --> E[Return and RSI bins]
    D -->|Inferred market state| F[Q-learning agent]
    E --> F
    C --> G[Holdout and walk-forward predictions]
    F --> H[Historical strategy replay]
    D --> I[Regime history and transition matrix]
    G --> J[Prepared research results]
    H --> J
    I --> J
    B --> K[FastAPI historical data service]
    J --> K
    K --> L[Interactive Plotly dashboard]
```

The Python research modules in [scripts/](scripts/) load historical prices, calculate features and fit the models. [app/prepare.py](app/prepare.py) runs the experiments and saves their results locally. The [FastAPI application](app/main.py) serves the prepared research and historical data to the browser; Plotly renders the charts. Changing a dashboard control selects or filters results without refitting the models.

## Engineering decisions

- **Chronological model evaluation.** Training uses earlier market dates and evaluation uses later dates. Feature transformations are fitted on the appropriate training partitions, and target dates cannot cross split boundaries.
- **Market-session awareness.** Indicators are calculated independently for each ticker. Session identifiers preserve missing trading days so one-day returns, targets and trading decisions retain their intended time horizon.
- **Interpretable modeling.** Bayesian probability tables expose the relationship between features and predicted direction. HMM transition probabilities describe learned state changes, and the Q-table maps observed states to trading actions.
- **Execution-aware simulation.** The agent makes decisions at the close and trades at the next open. The simulation accounts for overnight exposure, fees, slippage and open positions valued at the final close. It does not model order-book liquidity or market impact.
- **Separation of computation and presentation.** Model fitting and experiment reproduction happen during preparation. The local application reads the prepared results, keeping dashboard interactions lightweight.

See the [experiment guide](docs/README_experiments.md), [engineering notes](docs/engineering-notes.md) and [application guide](docs/markov-application.md) for implementation details.

## Run locally

The full application was tested on Ubuntu 24.04 with Python 3.12. Git and Python's `venv` module are required; historical data is bundled.

```bash
git clone --branch Milestone3 https://github.com/ryanrowe2/StockTradingAI-Project.git
cd StockTradingAI-Project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: pip==26.3
python -m pip install --require-hashes -r requirements-repro-py312.txt -r requirements-app.lock.txt
python -m pip check
python -m app.prepare --verify-walk-forward
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Initial preparation runs the historical experiments and may take several minutes. Restart the server after regenerating the research results.

[Mobile interface](docs/screenshots/markov-mobile.png) · [Application guide](docs/markov-application.md)

## Testing and reproducibility

The research suite contains 555 regression tests, with 90.3% branch-aware coverage in the published certification. Research tests passed on Linux with Python 3.10–3.12, Windows and macOS. The application has separate API, security and browser tests.

```bash
python -m scripts.verify_source_data
python -m scripts.verify_upstream_source
python -m scripts.refresh_notebooks --check
python -m scripts.walk_forward_evaluation
python -m pytest tests -q
python -m pytest app/tests -q
```

Explore the [data analysis notebook](notebooks/EDA_Preprocessing.ipynb), [Bayesian modeling notebook](notebooks/Model_Training_Evaluation.ipynb) and [HMM and reinforcement learning notebook](notebooks/HMM_and_RL_Experiments.ipynb).

[Certification records](docs/certification.md) · [Release manifest](RELEASE-SHA256SUMS.txt) · [Archived research documentation](docs/original-research-readme.md)

## Repository structure

| Path | Purpose |
| --- | --- |
| `scripts/` | Data preparation, indicators, model fitting, trading simulation and evaluation |
| `notebooks/` | Exploratory analysis and research experiments |
| `tests/` | Research regression tests |
| `app/` | Model preparation, API, browser interface and application tests |
| `data/raw/` | Historical price data |
| `docs/` | Research guides, experimental results and application screenshots |
| `requirements-repro-*.txt` | Platform-specific research dependencies |
| `requirements-app.lock.txt` | Linux application dependencies |

## References and license

[Project attribution](ATTRIBUTION.md) · [Dataset source and terms](data/raw/README.md) · [MIT software license](LICENSE). Third-party data and dependencies retain their respective terms.
