# Functional Specification Document (FSD)

## Sarmaya — AI-Driven KSE-100 Market Forecasting

| Field | Detail |
|---|---|
| **Product name** | Sarmaya — "KSE-100 forecasts, honestly." |
| **Document version** | 4.0 (delivered system) |
| **Date** | 2026-07-07 |
| **Team** | Inshal, Muhammad Faaiz (7th Semester, Software Engineering) |
| **Supervisor** | Sir Kamlesh |
| **Target market** | KSE-100, Pakistan Stock Exchange |
| **Prediction horizon** | Next trading day (close) + intraday near-real-time view |
| **Primary users** | FYP supervisor/evaluator (phase 1); retail investors (phase 2) |

> **Status of this document.** This FSD describes the system **as actually built and
> running**, which differs from the original proposal (FSD v3.0,
> `PSX_GANs_FYP_Specification.md`). The headline change: the multi-model
> (naive/ARIMA/LSTM/TimeGAN) comparison was reduced to a **single served model —
> ARIMA** — because it was the most accurate on average, and the app was redesigned
> into a modern web dashboard with explicit honesty features. The original spec is
> retained as design history.

---

## 1. Introduction

### 1.1 Purpose
Sarmaya is a web application that forecasts the **next-day closing price and trading
signal** for the 100 constituents of the KSE-100 index, using genuine market data
scraped from the Pakistan Stock Exchange. Its distinguishing goal is **honesty**: it
reports realistic accuracy, hides signals it cannot stand behind, and expresses every
forecast as a confidence range rather than a false-precise number.

### 1.2 Scope
The system:
- ingests real historical and live PSX data plus financial news;
- engineers technical-indicator features under strict anti-leakage controls;
- trains and evaluates an ARIMA forecaster per symbol;
- persists next-day forecasts, signals, and backtests to a database;
- independently verifies its own logged accuracy (a QA gate);
- serves the results through an authenticated, modern Streamlit dashboard.

Out of scope: real-money trading/order execution, portfolio management, intraday
tick-by-tick trading, and financial advice.

### 1.3 Definitions
| Term | Meaning |
|---|---|
| KSE-100 | Benchmark index of the Pakistan Stock Exchange (100 companies) |
| EOD | End-of-day (daily close) data |
| ARIMA | Auto-Regressive Integrated Moving Average — the served statistical model |
| Directional accuracy | % of days the predicted up/down direction matched reality |
| MAPE | Mean absolute percentage error |
| Signal | Buy / Hold / Sell derived from the predicted % move |
| Confidence range | Forecast expressed as predicted ± 1.28·RMSE (~80% band) |
| Trust tier | Per-stock classification that decides whether a signal is shown |
| Naive baseline | "tomorrow = today" — the skill floor used as an evaluation reference |

### 1.4 References
- `docs/TECHNICAL_PLAN.md` — implementation blueprint (with 2026-07-06 design update)
- `PSX_GANs_FYP_Specification.md` — original proposal (v3.0, design history)
- `config.yaml` — single source of truth for all parameters
- `README.md` — pipeline commands and quick start

---

## 2. Overall description

### 2.1 Product perspective
A self-contained pipeline + dashboard. A background pipeline (ingestion → features →
training → QA) writes precomputed results to a database; a read-only Streamlit web app
serves them. The two are decoupled so the web app can never trigger a scrape or a
train (rerun-safe), and so the heavy training stack is absent from the deployed app.

### 2.2 User classes
- **Supervisor / evaluator** — assesses methodology, honesty, and results.
- **Retail investor (phase 2)** — browses forecasts, signals, and accuracy per stock.
- **Operator/developer** — runs the ingestion/training pipeline and the scheduler.

### 2.3 Operating environment
- **Local**: Python 3.11, SQLite database, full pipeline + dashboard + scheduler.
- **Cloud**: Streamlit Cloud for the dashboard, Turso/libSQL as the hosted database
  (`APP_ENV=cloud`), a GitHub Actions cron for scheduled ingestion.

### 2.4 Constraints
- Data is next-day granularity; PSX EOD provides close + volume (+ open) but **no
  high/low**, so all indicators are close-based and candlestick wicks are unavailable.
- Next-day index/price movement is near a random walk; accuracy is intrinsically low.
- Streamlit Cloud memory budget excludes heavy ML frameworks from the deployed app.

### 2.5 Assumptions and dependencies
- The PSX DataPortal endpoints (`dps.psx.com.pk`) remain reachable and stable in shape.
- Config-driven URLs mean an endpoint change is a config edit, not a code change.

---

## 3. System architecture

### 3.1 Layered data flow
```
 PSX DataPortal            News sites
 (EOD + intraday)          (BR, Dawn)
        │                       │
        ▼                       ▼
 [L1/L2 Ingestion]        [News scraper] → [VADER sentiment]
   eod_loader / live_scraper        │
        │  (validation guard)       ▼
        ▼                       sentiment table
   prices / live_quotes ───────────┐
        │                          │
        ▼                          ▼
 [Feature build] SMA/EMA/RSI/MACD/Bollinger/volatility (+ optional sentiment)
        │
        ▼
 [Windowing 30d] → [Chronological split 70/15/15, no shuffle]
        │
        ▼
 [ARIMA per symbol]  fit → one-step-ahead rolling forecast → metrics
        │
        ▼
 predictions / model_metrics / backtests
        │
        ├──► [backfill_actuals] fills realized closes as they mature
        ├──► [qa_predictions]   independent accuracy verification gate
        ▼
 [Streamlit dashboard "Sarmaya"]  (read-only)
```

### 3.2 Technology stack
- **Language**: Python 3.11
- **Data/ML**: pandas, numpy, statsmodels (ARIMA), scikit-learn (scaling infra)
- **Ingestion**: requests, BeautifulSoup, vaderSentiment
- **Storage**: SQLite (local) / Turso libSQL (cloud), via SQLAlchemy
- **Web**: Streamlit, Plotly (interactive charts), bcrypt (auth)
- **CI**: GitHub Actions (pytest: leakage checks + prediction-QA)

### 3.3 Key modules
| Module | Responsibility |
|---|---|
| `src/ingestion/eod_loader.py` | Real EOD history from PSX DataPortal |
| `src/ingestion/live_scraper.py` | Intraday live quote |
| `src/ingestion/validation.py` | Plausibility guard (reject corrupt/outlier rows) |
| `src/features/indicators.py` | Causal technical indicators |
| `src/features/windowing.py` | 30-day sliding windows, next-day target |
| `src/models/split.py` | Chronological split + walk-forward folds |
| `src/models/arima.py` | ARIMA predictor (AIC order search, rolling forecast) |
| `src/evaluation/metrics.py` | RMSE, MAE, MAPE, directional accuracy |
| `src/evaluation/trust.py` | Trust tiers + confidence band (UI honesty logic) |
| `src/pipeline/train.py` | Train/evaluate ARIMA, persist forecast + backtest |
| `src/pipeline/qa_predictions.py` | Independent accuracy-verification gate |
| `app/` | Streamlit dashboard (theme, market, detail, live, auth) |

---

## 4. Data & model specification

### 4.1 Universe
The 100 official KSE-100 constituents (parsed from `dps.psx.com.pk/indices/KSE100`)
plus the KSE-100 index itself as a market-overview symbol. Sectors are populated from
the PSX symbol directory. Symbols with fewer than 200 usable rows are skipped.

### 4.2 Data provenance
- **Historical**: `GET /timeseries/eod/<SYMBOL>` → ~1,200 daily rows/symbol
  (2021→2026), tagged `source = psx_eod`. ~119k rows total.
- **Live**: `GET /timeseries/int/<SYMBOL>` → current value, day high/low, volume.
- **News/sentiment**: Business Recorder + Dawn headlines → daily VADER score.

### 4.3 Feature engineering (config-driven)
Window N = 30 trading days. Target = next-day close. Features: SMA(10,20), EMA(12,26),
RSI(14), MACD(12/26/9), Bollinger(20, 2σ) + width, realized volatility(20), plus OHLCV
where available and an optional market-level sentiment score. All indicators are
**causal** (no look-ahead).

### 4.4 Model — ARIMA (single served model)
- Per symbol, the (p, d, q) order is chosen by a small **AIC grid search** on the
  training close series; falls back to (1,1,1) on estimation failure.
- Forecasting is **genuine one-step-ahead** on a rolling/expanding history: each test
  day's observed close is appended (always a past value) before forecasting the next.
- **Rationale for single model**: across the universe ARIMA had the highest average
  directional accuracy (~51% vs LSTM ~48%, naive ~47%); the neural models did not beat
  it and added a heavy TensorFlow dependency, so they were removed. The comparison is
  retained as a thesis *finding*.

### 4.5 Anti-leakage controls (methodology)
- Purely **chronological** train/val/test split (70/15/15), **no shuffling** — the test
  set is always future.
- Train-only scaling infrastructure (`TrainOnlyScaler`) so fitted statistics never
  bleed from test into train.
- Windows never contain their own target; indicators are causal.
- Evaluation uses a binomial significance test; a **>68% directional accuracy on unseen
  data raises a leakage alarm**.

### 4.6 Signal & backtest
- `p > +0.5%` → Buy, `p < −0.5%` → Sell, else Hold (thresholds in config).
- Lightweight backtest vs buy-and-hold with a **0.15%/side** PSX cost model; reports
  strategy return, Sharpe, and max drawdown.

### 4.7 Honest targets
Directional accuracy **55–62%** (realistic band), MAPE **4–6%**; >68% signals leakage.

---

## 5. Functional requirements

| ID | Requirement |
|---|---|
| **FR-1** | Ingest genuine per-symbol EOD history from the PSX DataPortal through a validation guard into the `prices` table. |
| **FR-2** | Append the latest trading day for every symbol on demand / on schedule. |
| **FR-3** | Fetch a live intraday quote (value, day high/low, volume) per symbol. |
| **FR-4** | Scrape financial-news headlines and compute a daily sentiment score. |
| **FR-5** | Compute causal technical indicators per symbol. |
| **FR-6** | Build 30-day sliding windows with the next-day close as target. |
| **FR-7** | Train and evaluate an ARIMA model per symbol on a chronological split. |
| **FR-8** | Derive a Buy/Hold/Sell signal from the predicted % change. |
| **FR-9** | Authenticate users (register/login) with bcrypt-hashed passwords. |
| **FR-10** | Present a market overview: every stock's last close, next-day forecast range, and signal. |
| **FR-11** | Present a per-company detail view: interactive price chart, forecast range, accuracy, backtest. |
| **FR-12** | Log every forecast, backfill realized actuals, and independently verify logged accuracy (QA gate). |
| **FR-13** | Reject corrupt/implausible ingested values and audit rejects. |
| **FR-14** | Backtest the signal strategy against buy-and-hold after costs. |
| **FR-15** | Scale the universe to the full 100 KSE-100 constituents. |
| **FR-16** | **Confidence range** — express each forecast as predicted ± 1.28·RMSE. |
| **FR-17** | **Trust badge + hidden signals** — grade each stock by accuracy/significance and hide Buy/Hold/Sell where the model is no better than the honest target. |
| **FR-18** | **Sector filter + search + sort** on the market page. |
| **FR-19** | **Data-freshness indicator** — show "as of" date and flag stale data. |
| **FR-20** | **Modern themed UI** — branded, glass/gradient design, light/dark toggle, mobile-responsive. |
| **FR-21** | **Near-real-time live view** with 60-second auto-refresh (read-only). |

---

## 6. External interface requirements

### 6.1 User interface (screens)
- **Login** — branded sign-in / register (bcrypt).
- **Market overview (Home)** — brand hero, KSE-100 index card, and a responsive grid of
  glass stock cards: forecast range, % change, signal pill (or "🔒 hidden"), trust
  badge, sector tag; search, sector filter, sort; freshness banner.
- **Stock detail** — glass metric cards (last close, forecast range, signal), model-trust
  line, interactive Plotly price chart with the forecast band projected forward,
  predicted-vs-actual chart, and a backtest panel.
- **Live view** — current value + day high/low, 60-second auto-refresh.
- **Theme** — light/dark toggle; violet→indigo→cyan brand accent; mobile-responsive.

### 6.2 Data interfaces (PSX DataPortal)
`GET /timeseries/eod/<SYM>`, `GET /timeseries/int/<SYM>`, `GET /indices/KSE100`,
`GET /symbols`. All URLs are config-driven and degrade gracefully on failure.

### 6.3 Database schema (tables)
`symbols` (incl. `sector`), `prices`, `live_quotes`, `news`, `sentiment`,
`predictions`, `model_metrics`, `backtests`, `users`, `ingestion_log`,
`validation_rejects`. The `predictions` table is keyed by
(symbol, target_date, model_version) and holds predicted/actual close, abs error,
direction, and signal.

---

## 7. Non-functional requirements

| ID | Requirement |
|---|---|
| **NFR-1** | Live view refreshes every 60 seconds. |
| **NFR-2** | Scrapers degrade gracefully (return empty / cached on failure). |
| **NFR-3** | Scrape sources are isolated and swappable via config. |
| **NFR-4** | The dashboard is strictly read-only (no scrape/train on rerun). |
| **NFR-5** | Passwords are bcrypt-hashed; plaintext is never stored. |
| **NFR-6** | Deployable to Streamlit Cloud within its memory budget (no TensorFlow). |
| **NFR-7** | Reproducible: fixed seeds; deterministic split, AIC search, backtest. |
| **NFR-8** | Portable storage layer (SQLite ⇄ Turso libSQL) behind one data-access module. |
| **NFR-9** | Backend portability: plain DDL, idempotent schema init + additive migrations. |
| **NFR-10** | Usability: modern responsive UI, light/dark, honest labelling. |

---

## 8. Quality assurance & testing

- **Automated suite** (pytest, 92 tests in CI): validation guard, indicators, the
  **leakage check** (scaler/window/target), metrics + significance, signal thresholds,
  backtest math, auth (bcrypt), scrapers (offline fixtures), the **prediction-QA gate**,
  and the trust/confidence logic.
- **Prediction-QA gate** (`src/pipeline/qa_predictions.py`): independently recomputes
  `abs_error`, direction, `predicted_pct`, `signal`, MAPE, and directional accuracy from
  the raw `prices` table (trusts nothing stored), judges each symbol against the honest
  bands, and exits non-zero on failure so it can gate CI / a nightly run. Includes a
  flat-day float-precision tolerance so zero-move days are not false-flagged.

---

## 9. Results & limitations (honest reporting)

- Across 101 symbols, only **~15 land inside the honest 55–62% directional-accuracy
  band**; most hover near 50% (a coin flip). This is expected — next-day price movement
  is close to a random walk.
- The system **surfaces this transparently** rather than hiding it: signals are hidden
  on untrustworthy stocks, forecasts are shown as ranges, and per-stock accuracy is
  displayed. Chasing higher numbers would risk data leakage, which the QA gate guards
  against.
- MAPE is low (~1–2%) but, on a near-random-walk series, low MAPE is not evidence of
  skill — directional accuracy is the honest yardstick.

---

## 10. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Low predictive accuracy (random-walk market) | Honest bands, hidden signals, naive baseline as reference, transparent reporting |
| Overfitting / inflated accuracy | Chronological split, train-only scaling, binomial test, >68% leakage alarm, QA gate |
| PSX endpoint change/outage | Config-driven URLs, graceful degradation, validation guard |
| Corrupt ingested data | Plausibility guard + reject audit trail |
| Cloud memory limits | ML stack excluded from the read-only dashboard |

---

## 11. Future work
- Native ARIMA prediction intervals (in place of the empirical ±RMSE band).
- Per-symbol validation-based model selection if additional models are reintroduced.
- Watchlist + alerts, news/sentiment surfaced on the stock page, walk-forward view.
- Populate the live feed via the scheduled scraper on deployment.

---

## 12. Appendix — pipeline commands
```
python -m src.pipeline.load_history       # real EOD history (100 stocks + index)
python -m src.pipeline.load_sectors       # populate sectors from PSX
python -m src.pipeline.ingest_daily       # append latest trading day
python -m src.pipeline.poll_live          # one live quote per symbol
python -m src.pipeline.build_features     # indicators + windows
python -m src.pipeline.train              # train/evaluate ARIMA, persist outputs
python -m src.pipeline.backfill_actuals   # fill matured actuals
python -m src.pipeline.qa_predictions     # verify logged accuracy (gate)
python -m src.scheduler.runner            # 60s live + daily ingest
streamlit run app/Home.py                 # launch the dashboard
```
