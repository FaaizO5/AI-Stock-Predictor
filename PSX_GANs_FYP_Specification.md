# Functional Specification Document (FSD)

## AI-Driven Market Forecasting: Web Scraping PSX with GANs Model

> **⚠️ Design Update — 2026-07-06.** This spec describes the original multi-model
> (LSTM → TimeGAN, compared against naive/ARIMA) design, retained as design history.
> The delivered system serves a **single model — ARIMA** — because it was the most
> accurate on average across the universe; the LSTM/TimeGAN did not beat it and were
> removed. The comparison remains a thesis *finding* (the simple model won). Scope was
> also expanded from a 12-stock pilot to the **full 100 KSE-100 constituents** (real PSX
> DataPortal data), and the dashboard gained honesty features: **confidence ranges**,
> **per-stock trust badges that hide signals when the model is no better than chance**,
> **sector filter/search/sort**, and a **data-freshness** indicator. Honest headline
> result: next-day directional accuracy is near chance on most stocks (~15 of 101 within
> the honest 55–62% band), surfaced transparently rather than hidden.

| Field | Detail |
|---|---|
| **Project Title** | AI-Driven Market Forecasting: Web Scraping PSX with GANs Model |
| **Document Version** | 3.0 (gap-patched) |
| **Date** | June 2026 |
| **Team** | Inshal, Muhammad Faaiz (7th Semester, Software Engineering) |
| **Supervisor** | Sir Kamlesh |
| **Target Index** | KSE-100 (Pakistan Stock Exchange) |
| **Prediction Horizon** | Next-day movement + intraday near-real-time |
| **End Users** | Retail investors and financial analysts |

> **Title note:** The originally registered title read *"Marketing Forecasting."* Because this project forecasts the *market/stock* index — not marketing — this document uses **"Market Forecasting."** Confirm the corrected wording with your supervisor; if the original was a typo, update the official registration, otherwise revert to the registered title.

---

## Table of Contents

1. Introduction
2. Overall Description
3. Data Architecture (Revised)
4. System Architecture
5. Functional Requirements
6. Non-Functional Requirements
7. Machine Learning Model Specifications
8. Data Pipeline Specifications
9. Dashboard / UI Specifications
10. Technology Stack
11. Development Roadmap
12. Evaluation, Backtesting and Targets
13. Risks and Mitigation
14. Team Responsibilities
15. Deliverables
16. Disclaimer and Ethical Considerations

---

## 1. Introduction

### 1.1 Purpose

This document describes the complete functional and non-functional requirements of the AI-Driven Market Forecasting system. The system uses a Generative Adversarial Network (GAN), benchmarked against naive, ARIMA, and LSTM baselines, to forecast next-day movement of the KSE-100 index using historical price data and news sentiment. This version (3.0) revises the data acquisition strategy after the previously planned `yfinance` source (`^KSE`) became non-functional, and patches gaps identified in a pre-finalization review.

### 1.2 Intended Audience

- Project supervisor and evaluation committee
- Development team members
- End users: retail investors and financial analysts
- Future developers maintaining the system

### 1.3 Project Scope

The system scrapes and ingests historical and live KSE-100 data plus financial news, performs sentiment analysis, trains forecasting models (LSTM baseline → TimeGAN), backtests the resulting trading signal, and presents predictions through a Streamlit web dashboard with user authentication. Users register, log in, and view daily forecasts, sentiment trends, a live (1-minute refresh) index view, and historical model accuracy.

### 1.4 Out of Scope

- Trade execution or brokerage integration
- Individual stock-level prediction (KSE-100 index only for v1)
- True tick-by-tick real-time data (system is "near real-time, 1-minute refresh")
- Financial advice / guaranteed returns

### 1.5 Definitions and Acronyms

| Term | Definition |
|---|---|
| PSX | Pakistan Stock Exchange (formed 2016 from the Karachi, Lahore, Islamabad exchanges) |
| KSE-100 | The benchmark index of PSX — top 100 companies by market cap, quoted in index points |
| GAN | Generative Adversarial Network — two competing neural networks (generator + discriminator) |
| TimeGAN | GAN architecture specialized for time-series generation/forecasting |
| LSTM | Long Short-Term Memory — recurrent neural network for sequences |
| ARIMA | AutoRegressive Integrated Moving Average — statistical time-series baseline |
| Persistence / Naive baseline | Predicts "tomorrow = today" — the minimum-skill reference every model must beat |
| OHLCV | Open, High, Low, Close, Volume |
| RMSE / MAE / MAPE | Root Mean Square Error / Mean Absolute Error / Mean Absolute Percentage Error |
| Directional Accuracy | % of days the predicted up/down direction matches actual |
| Backtest | Simulated trading of the signal on historical data to measure realized return |
| NLP | Natural Language Processing |
| VADER / FinBERT | Sentiment models (lexicon-based / finance-tuned transformer) |

---

## 2. Overall Description

### 2.1 Product Perspective

A standalone web application integrating five subsystems: a multi-source data ingestion layer, a preprocessing/feature pipeline, a forecasting engine (baselines + GAN), a sentiment analysis module, and a Streamlit dashboard with authentication. It operates independently and modifies no external platform.

### 2.2 Product Functions (High Level)

- Ingest historical KSE-100 OHLCV (bulk) and append daily updates
- Scrape live KSE-100 index value for near-real-time display
- Scrape and score financial news sentiment
- Engineer technical-indicator and sentiment features
- Train and serve next-day forecasts from LSTM and TimeGAN models
- Backtest the buy/hold/sell signal against a buy-and-hold benchmark
- Display forecasts, signals, sentiment, and accuracy on a secure dashboard

### 2.3 User Classes

| User Class | Needs |
|---|---|
| Retail investor | Simple buy/hold/sell signal, plain-language forecast, live index view |
| Financial analyst | Raw forecast values, error metrics, model accuracy history, sentiment breakdown |
| Supervisor / evaluator | Evidence of methodology, baseline comparison, backtest, real-time capability |

### 2.4 Constraints

- No free official PSX API exists; data must be sourced via bulk export + scraping
- Free-tier compute (local machine / Streamlit Cloud) limits model size and refresh rate
- PSX market hours are weekday-only; no weekend/holiday ticks
- GAN training is unstable and compute-heavy
- **Limited training samples:** daily KSE-100 over ~10–15 years is only ~2,500–3,700 rows — small for a deep generative model (see Risk R-1)
- **GPU dependency:** TimeGAN training requires a GPU; the team will use Google Colab / Kaggle free GPU tiers, as local CPU training is impractical

### 2.5 Assumptions and Dependencies

- Investing.com historical export remains accessible for the one-time bulk pull
- PSX DataPortal (`dps.psx.com.pk`) remains scrapable for daily + live values
- News sites (Business Recorder, Dawn Business) remain scrapable
- **Historical news coverage is shallow:** scrapable headlines realistically reach back only ~1–2 years, not the full price history (see Section 3.4 and Risk R-3)
- The team has Python 3.10+, Git, and access to a free GPU runtime

---

## 3. Data Architecture (Revised)

This is the core change introduced in v2.0. Because `yfinance` (`^KSE`) now returns empty/placeholder data (a 0.0000 value tagged USD; the Yahoo history page returns 404), the system uses a **three-layer data strategy split by purpose**.

### 3.1 Layer 1 — Historical Training Set (One-Time, Manual)

| Attribute | Detail |
|---|---|
| **Source** | Investing.com → Karachi 100 → Historical Data → max range → export CSV |
| **Content** | 10+ years of daily OHLCV |
| **Method** | Manual export, committed to repo as the base training dataset |
| **Why** | Zero scraper maintenance; instantly de-risks the entire model |
| **Frequency** | Once (re-export only if extending history) |

### 3.2 Layer 2 — Daily Incremental Updates (Automated)

| Attribute | Detail |
|---|---|
| **Source** | PSX DataPortal historical (`dps.psx.com.pk/historical`) and/or PSX daily market-summary downloads |
| **Content** | Latest trading day OHLCV / closing values |
| **Method** | Scheduled scraper (APScheduler / cron) run after market close |
| **Frequency** | Once per trading day (evening) |

### 3.3 Layer 3 — Live / Intraday (Automated, Near-Real-Time)

| Attribute | Detail |
|---|---|
| **Source** | Live KSE-100 value on `dps.psx.com.pk` |
| **Content** | Current index value, day high/low, volume |
| **Method** | Scrape on a 60-second loop during market hours |
| **Frequency** | Every 60 seconds (market hours only) |

### 3.4 News / Sentiment Source

| Attribute | Detail |
|---|---|
| **Source** | Business Recorder, Dawn Business headlines |
| **Method** | BeautifulSoup + Requests scraper |
| **Output** | Daily aggregated sentiment score (feature input) |

**History-mismatch caveat (important):** historical headline archives are shallow, so the sentiment series will likely cover only the **recent ~1–2 years**, not the full 10+ year price history. The system therefore trains **two model variants** — one *price + technical only* (full history) and one *price + technical + sentiment* (recent window) — and reports both. Sentiment is treated as an enhancement, never a hard dependency.

### 3.5 Data Validation (Ingest Guardrail)

Every ingested row passes sanity checks **before** entering the database: numeric-type enforcement, rejection of zero/null/negative prices, plausibility range checks against the recent KSE-100 level, and duplicate-date detection. Anomalies are logged and skipped rather than silently stored. (This directly prevents a repeat of the `yfinance` `0.0000` failure mode polluting training data.)

### 3.6 Deprecated Source

`yfinance` / `^KSE` is **demoted to optional backup only**. Use only if a live test returns clean rows; do not build any required path on it. `psx-data-reader` (unmaintained, 2022, no KSE-100) is not used as a primary source.

---

## 4. System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     DATA INGESTION                       │
│  L1: Investing.com CSV (bulk)  →                         │
│  L2: PSX DataPortal scraper (daily)  →   SQLite DB       │
│  L3: PSX live scraper (60s)    →   (+ validation guard)  │
│  News scraper (Business Recorder / Dawn)  →              │
└───────────────────────────┬─────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────┐
│              PREPROCESSING & FEATURE ENGINE              │
│  Cleaning · normalization · technical indicators ·       │
│  sentiment scoring · sliding-window sequences            │
└───────────────────────────┬─────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────┐
│                  FORECASTING ENGINE                      │
│  Naive · ARIMA · LSTM baseline · TimeGAN (research)      │
│  → signal generation → backtest engine                   │
└───────────────────────────┬─────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────┐
│            STREAMLIT DASHBOARD + AUTH                     │
│  Login · daily forecast · signal · sentiment · live view │
│  · accuracy history (1-min auto-refresh)                 │
└─────────────────────────────────────────────────────────┘
```

**Live-refresh architecture note:** the 60-second live scraper does **not** run inside the Streamlit script. Streamlit re-executes top-to-bottom on every interaction, which conflicts with a long-running loop. Instead, a **separate background scheduler (APScheduler / cron) writes live values to SQLite**, and the Streamlit app only *reads* from the database on its auto-refresh. This decoupling is mandatory for the live view to work reliably.

---

## 5. Functional Requirements

| ID | Requirement |
|---|---|
| FR-1 | The system shall load the bulk historical KSE-100 OHLCV dataset into the database. |
| FR-2 | The system shall append the latest trading day's data via an automated daily scraper. |
| FR-3 | The system shall scrape the live KSE-100 value every 60 seconds during market hours. |
| FR-4 | The system shall scrape financial news headlines and compute a daily sentiment score. |
| FR-5 | The system shall compute technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, volatility). |
| FR-6 | The system shall generate sliding-window sequences for model input. |
| FR-7 | The system shall produce a next-day KSE-100 forecast from the LSTM and TimeGAN models. |
| FR-8 | The system shall derive a buy / hold / sell signal from the forecast using defined thresholds (see 7.1). |
| FR-9 | The system shall allow users to register and log in (basic credentials). |
| FR-10 | The system shall display the daily forecast, signal, sentiment trend, and live index view. |
| FR-11 | The system shall display historical model accuracy over time. |
| FR-12 | The system shall log every prediction with its eventual actual outcome for accuracy tracking. |
| FR-13 | The system shall validate every ingested data row and reject/log anomalous values before storage. |
| FR-14 | The system shall backtest the trading signal on historical data, including transaction costs, and report realized return versus a buy-and-hold benchmark. |
| FR-15 | The system shall support periodic model retraining on newly appended data. |

---

## 6. Non-Functional Requirements

| ID | Requirement |
|---|---|
| NFR-1 | **Performance** — dashboard pages load within 3 seconds; live view refreshes every 60 seconds. |
| NFR-2 | **Reliability** — a scraper failure on one layer must not crash the app; degrade gracefully to last cached data. |
| NFR-3 | **Maintainability** — each data source is an isolated, swappable module. |
| NFR-4 | **Usability** — retail-friendly default view; analyst detail behind a toggle. |
| NFR-5 | **Security** — passwords hashed (bcrypt/argon2); no plaintext credentials. |
| NFR-6 | **Portability** — runs locally and on Streamlit Cloud with the same codebase. |
| NFR-7 | **Reproducibility** — fixed random seeds; pinned dependencies in `requirements.txt`. |

---

## 7. Machine Learning Model Specifications

### 7.1 Prediction Target, Inputs, and Signal Rules

This section defines precisely **what the model predicts**, **what it predicts on**, and **how the signal is derived**.

**Prediction target (output):** the **next-day closing value of the KSE-100 index** — a single continuous number. This is a *regression* target (the model outputs the actual index level for the next trading day, e.g. 172,400 → 173,100). The system then derives, from this one value: direction, percentage change, and a buy/hold/sell signal.

Regression is chosen over pure up/down classification because it yields both the value *and* the direction, and supports the RMSE/MAE/MAPE metrics.

**Model inputs (parameters):** a **sliding window of the last N trading days** (default N = 30). Each day contributes:

| Feature group | Parameters |
|---|---|
| Price (OHLCV) | Open, High, Low, Close, Volume of KSE-100 |
| Technical indicators | SMA, EMA, RSI, MACD, Bollinger Bands, rolling volatility |
| Sentiment | Daily aggregated news sentiment score (recent-window variant only) |

**Signal thresholds (default, tunable):** let `p` = predicted % change versus today's close.

| Condition | Signal |
|---|---|
| `p > +0.5%` | Buy |
| `−0.5% ≤ p ≤ +0.5%` | Hold |
| `p < −0.5%` | Sell |

Thresholds are configurable and will be tuned during backtesting to balance signal frequency against accuracy.

**One prediction, plainly:** *given the last 30 days of [OHLCV + technical indicators + (optional) sentiment], predict tomorrow's KSE-100 close, then derive direction and a buy/hold/sell signal.*

### 7.2 Strategy — LSTM First, GAN Second

The pipeline is built and validated end-to-end with the LSTM **before** the GAN is attempted. Pure GANs for financial forecasting are unstable and frequently underperform a tuned LSTM; building LSTM-first guarantees a working, demoable system regardless of GAN convergence, and supplies a required baseline.

### 7.3 Baseline Models (must be beaten)

- **Naive / Persistence** — predicts "tomorrow = today." The critical sanity check: it exposes deceptively low MAPE and proves whether the model has any real skill. **Every other model must beat it on directional accuracy.**
- **ARIMA** — statistical reference establishing a classical-method floor.
- Metrics recorded for both: RMSE, MAE, MAPE, directional accuracy.

### 7.4 LSTM Baseline (Primary Working Model)

- Input: sliding-window sequences (default 30 days) of OHLCV + technical (+ sentiment) features.
- Architecture: stacked LSTM layers → dense output (next-day close).
- Loss: MSE; optimizer: Adam; early stopping on validation loss.
- Serves as the system's reliable fallback forecast.

### 7.5 TimeGAN (Research Contribution)

- Generator: LSTM/GRU producing synthetic next-step sequences.
- Discriminator: CNN or LSTM distinguishing real vs generated sequences.
- Purpose: the novelty for evaluation — the *comparison* against naive/ARIMA/LSTM is the thesis contribution, whether or not it wins on raw accuracy.
- Hyperparameters (batch size, latent dim, learning rate, epochs) tuned via time-series-aware search and documented.
- **Data-size caveat:** with only ~2,500–3,700 daily samples, the GAN may underfit or fail to converge. Mitigations: sequence/window augmentation, optional inclusion of intraday samples to enlarge the dataset, and honest reporting if it underperforms the LSTM (this is an acceptable, publishable result).
- **Compute:** trained on Google Colab / Kaggle free GPU.

### 7.6 Sentiment Module

- VADER for fast lexicon scoring; optional FinBERT for finance-tuned accuracy.
- Output: daily aggregate sentiment score appended as a model feature (recent-window variant).

### 7.7 Validation

- Chronological train/validation/test split (70/15/15) — **no shuffling**.
- Normalization (MinMaxScaler) fit on the **training set only**, then applied to validation/test — never before the split (prevents leakage).
- Walk-forward validation to mimic real deployment.
- **Statistical significance:** a binomial test confirms whether directional accuracy is significantly above 50%, rather than relying on the raw percentage alone.

---

## 8. Data Pipeline Specifications

| Stage | Detail |
|---|---|
| **Ingest** | Bulk CSV loader; daily scraper; live scraper; news scraper |
| **Validate** | Type checks, zero/null/negative rejection, range plausibility, duplicate-date detection; anomalies logged and skipped |
| **Store** | SQLite tables: `prices`, `news`, `sentiment`, `predictions` |
| **Clean** | Handle missing days / market holidays; remove outliers |
| **Normalize** | MinMaxScaler (fit on training set only) |
| **Feature** | SMA, EMA, RSI, MACD, Bollinger Bands, rolling volatility, sentiment score |
| **Window** | Configurable lookback (default 30 days) → 1-day-ahead target |
| **Schedule** | APScheduler / cron: daily ingest after close; live loop during hours (separate process writing to DB) |
| **Retrain** | Models retrained on appended data on a fixed cadence (default: weekly) to counter drift; retrained artifacts versioned in the repo |

---

## 9. Dashboard / UI Specifications

| Component | Detail |
|---|---|
| **Auth** | Register / login (hashed credentials) |
| **Home** | Today's forecast value + up/down direction + buy/hold/sell signal |
| **Live View** | Current KSE-100 value, day range, volume — 60-second auto-refresh (`st_autorefresh`), reading from DB written by the background scheduler |
| **Sentiment** | Daily sentiment trend chart + top contributing headlines |
| **Accuracy** | Historical predicted-vs-actual chart and running directional-accuracy / MAPE |
| **Backtest** | (Analyst view) cumulative signal return vs buy-and-hold, after costs |
| **Model Compare** | (Analyst view) Naive vs ARIMA vs LSTM vs TimeGAN metrics |
| **Framing** | Labelled "near real-time, 1-minute refresh" — not tick-by-tick |

---

## 10. Technology Stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| Scraping | BeautifulSoup4 + Requests (Selenium/Playwright only if a page is JS-rendered) |
| Data | Pandas, NumPy |
| Storage | SQLite |
| ML | TensorFlow / Keras, scikit-learn, statsmodels (ARIMA) |
| Sentiment | VADER, optional FinBERT (transformers) |
| Backtesting | Custom engine or `backtrader` / `vectorbt` |
| Compute (GAN) | Google Colab / Kaggle free GPU |
| Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit (+ `streamlit-autorefresh`) |
| Scheduling | APScheduler / cron |
| Version Control | Git + GitHub |

---

## 11. Development Roadmap

| Phase | Timeline | Output |
|---|---|---|
| **0 — Data foundation** | Week 1–2 | Investing.com bulk CSV loaded; validation guard + PSX daily scraper working; clean dataset on one command |
| **1 — Preprocessing & features** | Week 3 | Indicators + sentiment placeholder + windowed sequences; chronological splits |
| **2 — Baselines + LSTM (end-to-end)** | Week 4–5 | Naive + ARIMA + LSTM running through full pipeline; demoable |
| **3 — Sentiment layer** | Week 6 | News scraper + VADER/FinBERT scores integrated as features (recent-window variant) |
| **4 — TimeGAN** | Week 7–9 | GAN trained on GPU; head-to-head comparison vs naive/ARIMA/LSTM |
| **5 — Backtest + dashboard + auth + live** | Week 10–11 | Signal backtest; Streamlit app with login, forecast, signals, 60s live refresh |
| **6 — Evaluation & thesis** | Week 12+ | Full metrics + backtest + regime analysis report; written comparison; documentation |

**Strategic rule:** a reliably-demoing pipeline beats a fancy GAN that won't converge the night before evaluation. Always keep the LSTM fallback running.

---

## 12. Evaluation, Backtesting and Targets

### 12.1 Accuracy Metrics and Targets

| Metric | Target | Note |
|---|---|---|
| Directional Accuracy | 55–62% (realistic); 60–65% optimistic ceiling | Must beat the naive baseline; >68% on unseen data signals leakage |
| MAPE | 4–6% | Deceptive in isolation — only meaningful relative to the naive baseline |
| RMSE / MAE | Lower than naive, ARIMA, and LSTM | GAN must justify its complexity |
| Significance | p < 0.05 (binomial test vs 50%) | Confirms skill is real, not chance |
| Live refresh | 60 seconds | Satisfies "real-time" requirement as near-real-time |

### 12.2 Backtesting (Profitability Check)

Directional accuracy alone does not prove usefulness. The signal is backtested on the held-out test period:

- Simulate buy/hold/sell actions from the model's daily signal.
- Apply realistic **transaction costs** (PSX brokerage + taxes per side).
- Report **cumulative return, Sharpe ratio, and max drawdown** versus a **buy-and-hold benchmark**.
- A model can have 58% directional accuracy and still lose money after costs — the backtest is what reveals this.

### 12.3 Regime Analysis

Directional accuracy is reported **separately for bull, bear, and sideways segments** of the test period. Many models only work in trending markets; per-regime reporting is an honesty check and a thesis strength.

---

## 13. Risks and Mitigation

| ID | Risk | Mitigation |
|---|---|---|
| R-1 | **GAN data starvation** — only ~2,500–3,700 daily samples | Window/sequence augmentation; optional intraday samples; honest reporting if GAN underperforms LSTM |
| R-2 | Primary data source breaks (as `yfinance` did) | Three independent layers; manual CSV base needs no live source |
| R-3 | **Sentiment history too shallow** to match price history | Train price-only (full history) + price+sentiment (recent) variants; sentiment is optional |
| R-4 | GAN fails to converge | LSTM-first; LSTM is the guaranteed working fallback |
| R-5 | PSX page changes break scraper | Isolated scraper modules; cached last-good data; graceful degradation |
| R-6 | Signal unprofitable after transaction costs | Backtest with costs; tune thresholds; report honestly rather than overclaim |
| R-7 | Model drift over time | Scheduled weekly retraining on appended data |
| R-8 | Streamlit rerun model breaks live loop | Background scheduler writes to DB; Streamlit only reads |
| R-9 | Bad data poisoning training (e.g., 0.0000) | Ingest-time validation guard rejects/logs anomalies |
| R-10 | Overfitting / unrealistic accuracy claims | Walk-forward + binomial test; honest 55–62% targets; naive baseline comparison |
| R-11 | No GPU for GAN | Train on Colab / Kaggle free GPU |

---

## 14. Team Responsibilities

| Area | Owner |
|---|---|
| Data ingestion (3 layers) + scrapers + validation | _to assign_ |
| Preprocessing + feature engineering | _to assign_ |
| Modelling (naive, ARIMA, LSTM, TimeGAN) | _to assign_ |
| Sentiment module | _to assign_ |
| Backtesting engine | _to assign_ |
| Dashboard + auth | _to assign_ |
| Documentation + thesis | _to assign_ |

(Inshal & Faaiz to split per strengths; supervisor reviews each phase deliverable.)

---

## 15. Deliverables

1. Working three-layer data pipeline (bulk + daily + live) with validation guard and SQLite store
2. Preprocessing + feature-engineering module
3. Naive, ARIMA, LSTM baselines and TimeGAN model
4. News sentiment module (recent-window variant)
5. Backtesting engine with cost-adjusted return vs buy-and-hold
6. Streamlit dashboard with authentication and 60-second live refresh
7. Evaluation report (RMSE, MAE, MAPE, directional accuracy, significance, regime breakdown, backtest)
8. This Functional Specification Document
9. Final thesis with methodology, results, and comparative analysis
10. GitHub repository with pinned dependencies and reproducible setup

---

## 16. Disclaimer and Ethical Considerations

- **Not financial advice.** The system is an academic forecasting tool. Predictions are probabilistic and may be wrong; outputs must not be presented or used as investment advice or a guarantee of returns. A visible disclaimer appears on the dashboard.
- **No guaranteed returns.** Backtested or live performance does not guarantee future results; the buy/hold/sell signal is informational only.
- **Data sourcing.** Scraping respects each source's terms and rate limits; the project uses publicly available data for non-commercial academic purposes.
- **Transparency.** Model limitations, realistic accuracy ranges, and the persistence-baseline comparison are reported openly rather than headlined with inflated accuracy figures.

---

*Document v3.0 — gap-patched: title corrected to "Market," naive baseline + backtesting + regime + significance added, GAN data-size and sentiment-history caveats documented, validation guard, retraining cadence, live-refresh architecture, GPU plan, signal thresholds, and ethics/disclaimer section added.*
