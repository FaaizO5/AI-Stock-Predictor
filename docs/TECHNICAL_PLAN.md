# Technical Implementation Plan

**AI-Driven Market Forecasting: Web Scraping PSX with GANs**

> Companion to the Functional Specification (FSD v3.0, `PSX_GANs_FYP_Specification.md`).
> Build phase-by-phase against the roadmap in §7. This document is an implementation blueprint —
> no application code is written until a phase is started.

---

## ⚠️ Design Update — 2026-07-06 (supersedes the multi-model sections below)

The sections that follow describe the **original** naive / ARIMA / LSTM / TimeGAN
comparison design and are retained as design history. The delivered system differs:

- **Single served model: ARIMA.** Empirically, across the full universe ARIMA had the
  **highest average directional accuracy** (~51% vs LSTM ~48%, naive ~47%). The LSTM and
  TimeGAN did not beat it while adding a heavy TensorFlow dependency, so `naive.py`,
  `lstm.py`, and `timegan.py` were removed and the pipeline now trains/serves ARIMA only.
  The model-comparison stays in the thesis as a *finding* (the simple statistical model
  won); it is no longer part of the running app.
- **Universe scaled 12 → 100.** The pilot was expanded to the **full KSE-100 constituents**,
  loaded as genuine PSX DataPortal EOD history (`src/pipeline/load_history.py`).
- **Honesty features added to the dashboard:** per-forecast **confidence ranges**
  (predicted ± 1.28·RMSE), per-stock **trust badges** that **hide the Buy/Hold/Sell signal
  when directional accuracy is below the honest target**, a **sector filter + search + sort**
  on the market page, and a **data-freshness** indicator.
- **Honest finding, reported openly:** next-day directional accuracy is near chance on most
  stocks — only ~15 of 101 land inside the honest 55–62% band. This is surfaced in the UI
  (hidden signals) rather than hidden, and verified by the prediction-QA gate
  (`src/pipeline/qa_predictions.py`).

---

**Design decisions locked in:**
- **TimeGAN** — implemented from scratch in Keras (Yoon et al. 5-network design) on a single
  TensorFlow 2.15 stack; avoids `ydata-synthetic`'s old-TF lock-in and maximizes thesis novelty.
- **Auth** — custom bcrypt + SQLite `users` table (matches the SQLite-everything design).
- **Backtest** — custom lightweight pandas engine (full control over the PSX cost model).
- **Deployment** — must run on Streamlit Cloud, so a DB-abstraction layer bridges local SQLite ⇄
  hosted libSQL/Turso, GitHub Actions cron acts as the cloud scheduler, and local APScheduler gives
  true 60s. Honest caveat: true 60s only in local mode; cloud is ~5-min best-effort.

**Two distinct "remote" concerns (do not conflate):**
1. **Colab/Kaggle GPU** — only for TimeGAN training (and optional FinBERT batch scoring).
2. **GitHub Actions + Turso** — the cloud scheduler + persistent DB that make Streamlit Cloud viable.

## 1. Repository / Folder Structure

```
psx-forecasting/
├── README.md                        # setup, run commands, architecture summary
├── requirements-app.txt             # PINNED light deps for Streamlit dashboard (NO TensorFlow)
├── requirements.txt                 # PINNED local pipeline/training deps (incl. TensorFlow, CPU)
├── requirements-colab.txt           # PINNED GPU/training deps (TimeGAN, FinBERT)
├── .env.example                     # TURSO_DB_URL, TURSO_AUTH_TOKEN, APP_ENV
├── config.yaml                      # single source of truth: window N, thresholds, seeds, costs
├── .gitignore                       # data/*.db, data/processed/, .env, __pycache__
├── .github/workflows/
│   ├── daily_ingest.yml             # cron after PSX close → daily scraper + predict + backfill → Turso (FR-2,7,12)
│   ├── live_poll.yml                # cron ~5-min during market hours → live value to Turso (FR-3, cloud)
│   └── ci.yml                       # pytest incl. leakage check + naive-baseline gate
├── data/
│   ├── raw/investing_kse100.csv     # L1 bulk export, COMMITTED (FR-1)
│   ├── processed/                   # cached feature frames (gitignored)
│   ├── seed/psx_seed.db             # committed read-only DB snapshot for Cloud demo
│   └── psx_forecasting.db           # local working DB (gitignored)
├── models/
│   ├── lstm_price_only/             # saved_model + scaler.pkl + metadata.json
│   ├── lstm_price_sentiment/        # recent-window variant
│   ├── timegan_price_only/          # weights + scaler + metadata (trained on Colab)
│   └── registry.json                # active model versions per task
├── notebooks/
│   ├── 01_eda.ipynb                 # exploratory data analysis
│   ├── 02_lstm_baseline.ipynb       # LSTM experimentation
│   └── 03_timegan_colab.ipynb       # the Colab GPU training notebook (TimeGAN)
├── src/
│   ├── config.py                    # loads config.yaml + .env; sets all random seeds (NFR-7)
│   ├── db/
│   │   ├── connection.py            # SQLAlchemy engine: local sqlite ⇄ Turso libsql by APP_ENV
│   │   ├── schema.py                # table DDL / ORM models (§4)
│   │   └── repository.py            # typed read/write helpers; ONLY read path used by Streamlit
│   ├── ingestion/
│   │   ├── bulk_loader.py           # L1 Investing.com CSV → prices (FR-1)
│   │   ├── daily_scraper.py         # L2 PSX DataPortal daily OHLCV (FR-2, NFR-3)
│   │   ├── live_scraper.py          # L3 PSX live value, day hi/lo, volume (FR-3)
│   │   ├── news_scraper.py          # Business Recorder / Dawn headlines (FR-4)
│   │   └── validation.py            # ingest guardrail: type/zero/null/neg/range/dup (FR-13, R-9)
│   ├── features/
│   │   ├── indicators.py            # SMA/EMA/RSI/MACD/Bollinger/volatility (FR-5)
│   │   ├── sentiment.py             # VADER (primary) / FinBERT (optional) daily aggregate (FR-4)
│   │   ├── windowing.py             # sliding-window N→1 sequence builder (FR-6)
│   │   └── scaling.py               # MinMaxScaler fit-on-TRAIN-only wrapper (no leakage, §7.7)
│   ├── models/
│   │   ├── base.py                  # Predictor interface: fit/predict/save/load
│   │   ├── naive.py                 # persistence baseline (§7.3)
│   │   ├── arima.py                 # statsmodels / pmdarima auto_arima (§7.3)
│   │   ├── lstm.py                  # stacked LSTM regressor (§7.4, FR-7)
│   │   ├── timegan.py               # from-scratch 5-network TimeGAN (§7.5, FR-7)
│   │   └── split.py                 # chronological 70/15/15 + walk-forward folds (§7.7)
│   ├── signal/
│   │   └── rules.py                 # forecast → % change → buy/hold/sell thresholds (FR-8)
│   ├── evaluation/
│   │   ├── metrics.py               # RMSE / MAE / MAPE / directional accuracy
│   │   ├── significance.py          # binomial test vs 50% (§7.7)
│   │   ├── regime.py                # bull/bear/sideways segmentation (§12.3)
│   │   └── backtest.py              # signal backtest w/ PSX costs vs buy-and-hold (FR-14)
│   ├── scheduler/
│   │   └── runner.py                # APScheduler: 60s live loop + daily ingest (LOCAL only) (R-8)
│   └── pipeline/                    # thin CLI entrypoints (shared by scheduler + GH Actions)
│       ├── load_bulk.py             # one-command bulk load (Phase 0 DoD)
│       ├── ingest_daily.py          # run L2 scraper + validate + store
│       ├── poll_live.py             # run L3 scraper + validate + store
│       ├── build_features.py        # prices(+sentiment) → feature/window cache
│       ├── train.py                 # train one model variant, log metrics, register
│       ├── predict_eod.py           # produce next-day forecast + signal, log prediction (FR-12)
│       └── backfill_actuals.py      # fill predictions.actual_close/correct_direction once close known (FR-12)
├── app/
│   ├── Home.py                      # Streamlit entry + auth gate + today's forecast/signal (FR-10)
│   ├── auth.py                      # bcrypt register/login, session_state gate (FR-9, NFR-5)
│   └── pages/
│       ├── 1_Live_View.py           # 60s autorefresh, reads DB only (FR-10, NFR-1, R-8)
│       ├── 2_Sentiment.py           # sentiment trend + top headlines (FR-10)
│       ├── 3_Accuracy.py            # predicted-vs-actual + running dir-acc/MAPE (FR-11)
│       ├── 4_Backtest.py            # [analyst] cumulative return vs buy-hold (FR-14)
│       └── 5_Model_Compare.py       # [analyst] naive/ARIMA/LSTM/TimeGAN metrics
└── tests/
    ├── test_validation.py           # guardrail rejects bad rows
    ├── test_indicators.py           # indicator correctness vs known fixtures
    ├── test_scaling_leakage.py      # LEAKAGE CHECK (scaler/window/target)
    ├── test_split.py                # chronological order preserved, no overlap
    ├── test_naive_gate.py           # NAIVE-BASELINE SANITY GATE
    ├── test_signal.py               # threshold boundaries
    └── test_backtest.py             # cost math + buy-hold parity
```

## 2. Module Breakdown

Format — **Responsibility · Inputs · Outputs · Key API · FSD coverage**.

### Ingestion
- **`ingestion/bulk_loader.py`** — Parse the one-time Investing.com CSV into the `prices` table.
  In: `data/raw/investing_kse100.csv`. Out: validated rows in `prices`.
  API: `load_bulk(csv_path) -> IngestReport`. → **FR-1**.
- **`ingestion/daily_scraper.py`** — Scrape latest trading day from PSX DataPortal `/historical`.
  In: HTTP (requests+BS4; Selenium only if JS-rendered). Out: 1 validated row → `prices`.
  API: `fetch_latest_day() -> RawRow`. Graceful failure (returns None, logs). → **FR-2, NFR-2, NFR-3, R-5**.
- **`ingestion/live_scraper.py`** — Scrape current KSE-100 value, day high/low, volume.
  In: HTTP. Out: row → `live_quotes`. API: `fetch_live() -> RawQuote`. → **FR-3**.
- **`ingestion/news_scraper.py`** — Scrape Business Recorder / Dawn Business headlines.
  In: HTTP. Out: rows → `news`. API: `fetch_headlines(date) -> list[Headline]`. → **FR-4, R-3**.
- **`ingestion/validation.py`** — The mandatory ingest guardrail. Numeric-type enforcement,
  reject zero/null/negative, plausibility band vs recent KSE-100 level (±X%), duplicate-date
  detection. Anomalies logged to `validation_rejects` + `ingestion_log`, never stored as data.
  API: `validate_price_row(row, recent_ref) -> (ok: bool, reason: str|None)`. → **FR-13, R-2, R-9**.

### Features
- **`features/indicators.py`** — Compute SMA, EMA, RSI, MACD, Bollinger Bands, rolling volatility
  from `prices`. In: price DataFrame. Out: feature DataFrame. API: `add_indicators(df) -> df`. → **FR-5**.
- **`features/sentiment.py`** — Score headlines (VADER primary; FinBERT optional) and aggregate to
  a daily score. In: `news` rows. Out: `sentiment` rows. API: `score_daily(date) -> SentimentRow`. → **FR-4, §7.6, R-3**.
- **`features/windowing.py`** — Build `(samples, N=30, F)` sequences with 1-day-ahead targets.
  In: feature DataFrame. Out: `(X, y, dates)`. API: `make_windows(df, n, target_col)`. → **FR-6**.
- **`features/scaling.py`** — MinMaxScaler wrapper that is **fit on train slice only** then applied
  to val/test. In: split arrays. Out: scaled arrays + fitted scaler. API: `fit_train_only(X_train); transform(X)`. → **§7.7 (no leakage), R-10**.

### Models (all implement `models/base.Predictor`)
- **`naive.py`** — `predict(t+1)=close(t)`. The skill floor every model must beat. → **§7.3, R-10**.
- **`arima.py`** — `pmdarima.auto_arima` on close series; classical floor. → **§7.3**.
- **`lstm.py`** — Stacked LSTM regressor (arch in §5). Two variants (price-only, price+sentiment).
  Trains locally. → **FR-7, §7.4, R-4 (fallback)**.
- **`timegan.py`** — From-scratch 5-network TimeGAN (arch in §5). Trains on Colab GPU; here only
  loaded for inference + used to augment LSTM training data. → **FR-7, §7.5, R-1**.
- **`split.py`** — `chronological_split(70/15/15)` (no shuffle) + `walk_forward_folds()`. → **§7.7**.

### Signal / Evaluation
- **`signal/rules.py`** — `p = (pred_close - last_close)/last_close`; Buy `p>+0.5%`, Sell `p<−0.5%`,
  else Hold (thresholds from `config.yaml`). → **FR-8, §7.1**.
- **`evaluation/metrics.py`** — RMSE, MAE, MAPE, directional accuracy. → **§7.3, §12.1**.
- **`evaluation/significance.py`** — `binom_test(correct, n, 0.5)` → p-value. → **§7.7, §12.1**.
- **`evaluation/regime.py`** — Segment test period into bull/bear/sideways, report dir-acc per regime. → **§12.3**.
- **`evaluation/backtest.py`** — Apply daily signal over test period with PSX per-side costs;
  output cumulative return, Sharpe, max drawdown vs buy-and-hold. → **FR-14, §12.2, R-6**.

### Orchestration / App
- **`scheduler/runner.py`** — APScheduler (LOCAL): daily ingest job after close + 60s live job
  during market hours; writes DB only. Never imported by Streamlit. → **FR-3, §4 note, R-8**.
- **`pipeline/*.py`** — CLI entrypoints reused by both the local scheduler and GitHub Actions.
  `backfill_actuals.py` runs inside the daily job: for any matured `predictions` row whose
  `target_date` now exists in `prices`, it writes `actual_close`, `abs_error`, and
  `correct_direction` (closes the FR-12 loop feeding the Accuracy page). → **FR-1/2/3/12/15**.
- **`app/auth.py`** — bcrypt hash/verify, register/login, `users` table, `st.session_state` gate. → **FR-9, NFR-5**.
- **`app/Home.py` + `app/pages/*`** — read-only dashboard via `db/repository.py`; `streamlit-autorefresh`
  on Live View. Retail-default view, analyst detail behind toggle. → **FR-10/11/14, NFR-1, NFR-4, §9**.

## 3. End-to-End Data Flow

```
            ┌──────────────────────── INGESTION ────────────────────────┐
 L1 Investing.com CSV ─┐                                                 │
 L2 PSX daily scraper ─┼─► validation.py (FR-13 guard) ─► [reject→log]   │
 L3 PSX live scraper ──┘                    │                            │
 News scraper ─────────────────────────────►│                            │
            └───────────────────────────────┼────────────────────────────┘
                                             ▼
                                   SQLite / Turso DB
                       (prices · live_quotes · news · sentiment ·
                        predictions · model_metrics · backtests · users)
                                             │
                          build_features.py  ▼
                 indicators + daily sentiment + MinMax(train-fit) + windows (N=30)
                                             │
                    chronological 70/15/15 split (no shuffle, §7.7)
                                             ▼
        ┌──────────────── FORECASTING ENGINE ────────────────┐
        │  naive · ARIMA · LSTM(local) · TimeGAN(Colab GPU)   │
        │  walk-forward · metrics · binomial sig · regimes    │
        └────────────────────────┬────────────────────────────┘
                                  ▼
            predict_eod.py → next-day close → signal/rules.py (Buy/Hold/Sell)
                                  │                       │
                                  ▼                       ▼
                    log to predictions (FR-12)     backtest.py vs buy-and-hold
                                  │   ▲              (PSX costs, Sharpe, DD)
   backfill_actuals.py (next day) ───┘                      │
                                  ▼
          ┌──────── STREAMLIT DASHBOARD (READ-ONLY) ────────┐
          │ auth → Home(forecast/signal) · Live(60s) ·       │
          │ Sentiment · Accuracy · Backtest · Model-Compare  │
          └──────────────────────────────────────────────────┘

 Writers: scheduler (local) / GitHub Actions (cloud) → DB.   Reader: Streamlit only.  (R-8)
```

## 4. Database Schema

SQLite/libSQL. Dates ISO `YYYY-MM-DD`. `prices.date` is the natural key other tables reference.

| Table | Columns (type) | Keys |
|---|---|---|
| **prices** | id INTEGER PK; date TEXT UNIQUE NOT NULL; open REAL; high REAL; low REAL; close REAL NOT NULL; volume INTEGER; source TEXT; ingested_at TEXT | PK id; UNIQUE date |
| **live_quotes** | id PK; ts TEXT NOT NULL; value REAL NOT NULL; day_high REAL; day_low REAL; volume INTEGER; source TEXT | PK id; INDEX(ts) |
| **news** | id PK; date TEXT; source TEXT; headline TEXT; url TEXT UNIQUE; fetched_at TEXT | PK id; UNIQUE url |
| **sentiment** | id PK; date TEXT UNIQUE; model TEXT; mean_score REAL; n_headlines INT; n_pos INT; n_neg INT; n_neu INT | PK id; UNIQUE date; FK date→prices.date |
| **predictions** | id PK; predicted_at TEXT; target_date TEXT; model_name TEXT; model_version TEXT; predicted_close REAL; predicted_pct REAL; signal TEXT; actual_close REAL NULL; abs_error REAL NULL; correct_direction INT NULL | PK id; UNIQUE(target_date,model_version); FK target_date→prices.date |
| **model_metrics** | id PK; model_name TEXT; model_version TEXT; split TEXT; regime TEXT; rmse REAL; mae REAL; mape REAL; dir_acc REAL; p_value REAL; created_at TEXT | PK id |
| **backtests** | id PK; model_version TEXT; period_start TEXT; period_end TEXT; strategy_return REAL; buyhold_return REAL; sharpe REAL; max_drawdown REAL; cost_per_side REAL; created_at TEXT | PK id |
| **users** | id PK; username TEXT UNIQUE NOT NULL; password_hash TEXT NOT NULL; role TEXT DEFAULT 'retail'; created_at TEXT | PK id; UNIQUE username |
| **ingestion_log** | id PK; ts TEXT; layer TEXT; status TEXT; rows_ok INT; rows_rejected INT; message TEXT | PK id |
| **validation_rejects** | id PK; ts TEXT; layer TEXT; raw_payload TEXT; reason TEXT | PK id |

`role` ∈ {retail, analyst} gates analyst-only pages. FKs are logical (SQLite FK enforcement
enabled via `PRAGMA foreign_keys=ON`).

## 5. Model Architecture Detail

### 5.1 LSTM (local, primary working model — §7.4)
- **Input**: `(batch, N=30, F)`. `F` ≈ 12 (5 OHLCV + ~6 indicators) for price-only; +1 for sentiment variant.
- **Layers**: `LSTM(64, return_sequences=True)` → `Dropout(0.2)` → `LSTM(32)` → `Dropout(0.2)`
  → `Dense(16, relu)` → `Dense(1, linear)` (scaled next-day close).
- **Loss**: MSE. **Optimizer**: Adam(lr=1e-3). **Batch**: 32. **Epochs**: ≤200.
- **Callbacks**: EarlyStopping(monitor=val_loss, patience=15, restore_best_weights=True);
  ReduceLROnPlateau(factor=0.5, patience=7).
- **Seeds**: `python/numpy/tf` fixed from `config.yaml` (NFR-7). Target inverse-transformed for metrics.

### 5.2 TimeGAN (Colab GPU — §7.5, Yoon et al. 2019)
- **Components** (each GRU-stacked, `hidden_dim=24`, `num_layers=3`, `seq_len=30`):
  Embedder (real→latent), Recovery (latent→real), Generator (z→latent),
  Supervisor (next-step latent dynamics), Discriminator (real vs synthetic latent).
- **`z_dim`** = feature dim `F`. **Batch**: 128. **Optimizer**: Adam(lr=1e-3).
- **Training (3 phases)**: (1) embedding/autoencoder ~10k iters — reconstruction MSE;
  (2) supervised ~10k iters — next-step MSE in latent; (3) joint ~10k iters — adversarial BCE +
  supervised MSE + moment-matching (mean/var) loss.
- **Use in this project**: (a) generate synthetic OHLCV windows to augment scarce LSTM training data
  (R-1); (b) a TimeGAN forecasting head (recovery∘supervisor∘embedder of the last window → next-day
  close) compared head-to-head vs naive/ARIMA/LSTM.
- **Artifacts**: saved weights + `scaler.pkl` + `metadata.json` (seeds, hyperparams, git SHA).
- **Data-starvation mitigations**: window augmentation, optional intraday samples, honest reporting
  if it underperforms LSTM (acceptable result, §7.5/R-1).

## 6. Local vs Colab vs Cloud Execution Split

### 6.1 Local machine
Ingestion (all layers), validation, DB writes, feature build, naive/ARIMA, **LSTM training**
(CPU fine for ~3k rows), signal, backtest, evaluation, **APScheduler** (true 60s live + daily),
and the Streamlit app for dev. Targets local `data/psx_forecasting.db` or Turso via `APP_ENV`.

### 6.2 Colab / Kaggle GPU (model training only)
**Runs there**: TimeGAN training; optional FinBERT batch scoring of historical headlines.
**Artifact transfer**:
1. Export the processed feature window cache (or commit it) so Colab trains on identical data.
2. `03_timegan_colab.ipynb` mounts Google Drive, trains, writes `timegan_price_only/` (weights +
   `scaler.pkl` + `metadata.json` with git SHA, seeds, hyperparams).
3. Download the folder → commit under `models/` → bump `models/registry.json`.
4. Local/Cloud inference loads the committed artifact via `models/base.load()`. **No GPU needed for inference.**

### 6.3 Streamlit Cloud + GitHub Actions + Turso (production serving)
The Cloud filesystem is ephemeral with no persistent process, so:
- **Turso (hosted libSQL)** is the persistent DB; `db/connection.py` selects it when `APP_ENV=cloud`.
- **GitHub Actions cron** is the cloud scheduler: `daily_ingest.yml` (after PSX close) and
  `live_poll.yml` (~5-min during market hours) run `pipeline/*` against Turso using repo secrets.
- **Streamlit Cloud app** reads Turso only (never schedules) and installs `requirements-app.txt`
  (no TensorFlow) — it renders precomputed `predictions`/`model_metrics`/`backtests` rows, so it
  stays well within the free-tier memory budget. Prediction generation happens in GitHub Actions.
- **Honest caveat**: true 60s refresh is **local-only**; cloud live is ~5-min best-effort (GitHub
  cron granularity). Dashboard labels it "near real-time" per FSD §1.4/§9. A committed
  `data/seed/psx_seed.db` lets the Cloud demo render instantly before the first cron write.

## 7. Build Order (roadmap phases 0–6, each with Definition of Done)

**Phase 0 — Data foundation (Wk 1–2)**
- [ ] Repo skeleton, `config.yaml`, `requirements*.txt`, `db/schema.py`, `db/connection.py`.
- [ ] **Validate the Turso/libSQL path** (connect, create tables, round-trip a row) before anything
  depends on it; fall back to local SQLite + raw client if the SQLAlchemy dialect is unstable.
- [ ] `validation.py` + `bulk_loader.py` + `daily_scraper.py`; `pipeline/load_bulk.py`.
- **DoD**: one command (`python -m src.pipeline.load_bulk`) loads the Investing.com CSV through the
  validation guard into the DB; daily scraper appends today's row; bad rows land in `validation_rejects`;
  the same code writes to both local SQLite and Turso via `APP_ENV`.

**Phase 1 — Preprocessing & features (Wk 3)**
- [ ] `indicators.py`, `windowing.py`, `scaling.py` (train-only fit), `split.py`; sentiment placeholder column.
- **DoD**: `build_features.py` produces `(X,y)` windows with a clean chronological 70/15/15 split;
  `test_scaling_leakage.py` passes.

**Phase 2 — Baselines + LSTM end-to-end (Wk 4–5)**
- [ ] `naive.py`, `arima.py`, `lstm.py`, `metrics.py`, `significance.py`, `signal/rules.py`,
  `predict_eod.py`, `backfill_actuals.py`.
- **DoD**: all four run through the full pipeline; metrics logged to `model_metrics`; LSTM **beats
  naive on directional accuracy** (`test_naive_gate.py` passes); a next-day signal is produced &
  logged; `backfill_actuals.py` fills `actual_close`/`correct_direction` for matured predictions (FR-12).

**Phase 3 — Sentiment layer (Wk 6)**
- [ ] `news_scraper.py`, `sentiment.py` (VADER; optional FinBERT), wire sentiment feature into the
  recent-window LSTM variant.
- **DoD**: `sentiment` table populated; price+sentiment LSTM variant trains on the recent window and
  is reported alongside the price-only variant (R-3).

**Phase 4 — TimeGAN (Wk 7–9)**
- [ ] `timegan.py` + `03_timegan_colab.ipynb`; train on Colab; commit artifact; head-to-head comparison.
- **DoD**: TimeGAN trains on GPU, artifact loads locally, metrics logged; honest naive/ARIMA/LSTM/TimeGAN
  comparison table produced (TimeGAN need not win — R-1/R-4).

**Phase 5 — Backtest + dashboard + auth + live (Wk 10–11)**
- [ ] `backtest.py`, `scheduler/runner.py`, `.github/workflows/*`, `app/auth.py`, `app/Home.py`, all pages.
- **DoD**: signal backtested with PSX costs vs buy-and-hold (Sharpe + max DD); Streamlit app with
  login, forecast, signal, sentiment, accuracy, and a 60s-refreshing Live View reading DB written by
  the separate scheduler; deployed to Streamlit Cloud against Turso.

**Phase 6 — Evaluation & thesis (Wk 12+)**
- [ ] `regime.py`; full metrics/backtest/regime report; retraining cadence wired (`train.py` weekly).
- **DoD**: evaluation report (RMSE/MAE/MAPE/dir-acc/significance/regime/backtest); weekly retrain job;
  reproducible setup documented in README.

## 8. Pinned Dependencies + Environment Setup

Three requirement sets keep TensorFlow out of the memory-constrained Streamlit Cloud app — the
dashboard reads precomputed predictions from the DB and never loads a model.

**`requirements-app.txt`** (Streamlit Cloud dashboard — NO TensorFlow):
```
python==3.10.*
pandas==2.2.2
numpy==1.26.4
streamlit==1.35.0
streamlit-autorefresh==1.0.1
plotly==5.22.0
bcrypt==4.1.3
SQLAlchemy==2.0.30
libsql-experimental==0.0.41   # Turso/libSQL client — VALIDATE FIRST (see note)
python-dotenv==1.0.1
pyyaml==6.0.1
```
**`requirements.txt`** (local pipeline + training, CPU — superset incl. TF):
```
-r requirements-app.txt
tensorflow==2.15.0
scikit-learn==1.4.2
statsmodels==0.14.2
pmdarima==2.0.4               # if wheel/build fails, fall back to statsmodels ARIMA
beautifulsoup4==4.12.3
requests==2.31.0
lxml==5.2.1
vaderSentiment==3.3.2
matplotlib==3.8.4
APScheduler==3.10.4
pytest==8.2.0
```
**`requirements-colab.txt`** (GPU training):
```
tensorflow==2.15.0
numpy==1.26.4
pandas==2.2.2
transformers==4.41.2     # optional FinBERT
tqdm==4.66.4
```
**Turso/libSQL note (validate first):** the libSQL Python client and its SQLAlchemy integration
move fast and pins drift. Confirm a working `db/connection.py` against Turso in Phase 0 before
relying on it; if the SQLAlchemy dialect is unstable, use the raw `libsql-experimental` client
behind the same `repository.py` interface, or keep local SQLite and treat Turso as the cloud-only
backend. This is the single dependency most likely to need adjustment.

**Reproducibility (NFR-7):** beyond fixed `python/numpy/tf` seeds in `config.yaml`, set
`TF_DETERMINISTIC_OPS=1` and call `tf.config.experimental.enable_op_determinism()` in `config.py`.

**Setup**: `python -m venv .venv` → activate → `pip install -r requirements.txt` →
`cp .env.example .env` (set TURSO creds + `APP_ENV=local`) → `python -m src.pipeline.load_bulk` →
`streamlit run app/Home.py`. Streamlit Cloud installs `requirements-app.txt` only. Selenium added
only if a target page proves JS-rendered (NFR-3 keeps scrapers swappable).

## 9. Testing Strategy

- **Unit**: `test_validation.py` (rejects zero/null/negative/duplicate/out-of-range);
  `test_indicators.py` (SMA/RSI/MACD vs hand-computed fixtures); `test_signal.py` (threshold
  boundaries at ±0.5%); `test_backtest.py` (cost arithmetic; zero-cost strategy == buy-and-hold);
  `test_split.py` (chronological order, no train/val/test overlap).
- **Leakage check** (`test_scaling_leakage.py`, the explicit guard for §7.7/R-10): assert the
  MinMaxScaler is fit on the train slice **only** (params unchanged when val/test withheld); assert
  no window straddles a split boundary; assert target `y[t]` uses no feature from `> t`.
- **Naive-baseline sanity gate** (`test_naive_gate.py`, run in `ci.yml`): load latest
  `model_metrics`; **fail the build** if any trained model's validation directional accuracy ≤ naive,
  or if dir-acc > 68% on unseen data (leakage alarm per §12.1).

## 10. Risk Register → Technical Mitigation (FSD §13)

| ID | Risk | Technical mitigation in this design |
|---|---|---|
| R-1 | GAN data starvation (~2.5–3.7k rows) | TimeGAN window/synthetic augmentation in `timegan.py`; optional intraday samples; honest comparison reporting |
| R-2 | Primary source breaks | 3 isolated ingestion modules + committed L1 CSV needs no live source; `validation.py` blocks bad rows |
| R-3 | Sentiment history shallow | Two variants: price-only (full history) + price+sentiment (recent window); sentiment optional |
| R-4 | GAN won't converge | LSTM-first; LSTM is the guaranteed fallback served from `models/lstm_*` |
| R-5 | PSX page changes break scraper | Swappable scraper modules (NFR-3); `repository.py` serves last-good cached data; graceful None return |
| R-6 | Signal unprofitable after costs | `backtest.py` applies PSX per-side costs; thresholds tunable in `config.yaml`; report honestly |
| R-7 | Model drift | `pipeline/train.py` weekly retrain job; versioned artifacts in `models/` + `registry.json` |
| R-8 | Streamlit rerun breaks live loop | Separate `scheduler/runner.py` (local) / GitHub Actions (cloud) write DB; Streamlit reads only |
| R-9 | Bad data poisoning training | `validation.py` ingest guardrail; rejects → `validation_rejects`, never stored as data |
| R-10 | Overfitting / unrealistic accuracy | Train-only scaler + walk-forward + binomial test + naive gate + >68% leakage alarm |
| R-11 | No GPU for GAN | Colab/Kaggle training; CPU-only inference of committed artifacts |

---

## Verification (when building each phase)
- Run `pytest` → leakage check + naive-baseline gate pass.
- `python -m src.pipeline.load_bulk` populates `prices`; inject a `0.0000` row → confirm it lands in
  `validation_rejects`, not `prices`.
- Train LSTM → confirm `model_metrics` row beats naive dir-acc.
- Start `scheduler/runner.py`, open Live View → value refreshes every 60s from DB.
- Run `backtest.py` → cumulative return + Sharpe + max DD vs buy-and-hold rendered on Backtest page.
- Deploy to Streamlit Cloud with `APP_ENV=cloud` → reads Turso; GitHub Actions cron writes a fresh row.
