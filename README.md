# AI-Driven Market Forecasting — PSX stocks (Binance-style) with GANs

Final Year Project: a **Binance-style multi-stock** forecaster for the Pakistan
Stock Exchange. For each company (plus the KSE-100 index) it runs a multi-source
data pipeline, baselines (naive, ARIMA), an LSTM, and a TimeGAN, derives a next-day
forecast + Buy/Hold/Sell signal, and backtests the signal against buy-and-hold. A
Streamlit dashboard shows a **market overview list** of all stocks; clicking a stock
opens its **detail page** (chart, forecast, accuracy, backtest). Per-stock models
(one set per company); a ~12 large-cap **pilot** scales toward the full KSE-100.

Built to the spec in [`PSX_GANs_FYP_Specification.md`](PSX_GANs_FYP_Specification.md)
and the blueprint in [`docs/TECHNICAL_PLAN.md`](docs/TECHNICAL_PLAN.md).

> **Not financial advice.** Academic forecasting tool; predictions are probabilistic
> and may be wrong. Live view is "near real-time" (1-minute refresh), not tick-by-tick.

## Data
**Real data is the default.** `python -m src.pipeline.load_history` pulls genuine
per-symbol daily history (close + volume + open, ~5 yrs) from the verified PSX
DataPortal JSON endpoints (`dps.psx.com.pk/timeseries/eod/<SYM>`), and the live view
reads `…/timeseries/int/<SYM>`. No high/low are provided, which is fine — every
technical indicator we use is close-based. Every row passes the validation guard
(zero/null/negative, range, duplicate, and a split-cascade-safe daily-move check).

A **synthetic** generator (`scripts/generate_sample_data.py` + `load_bulk`) remains
as an offline fallback for development without network.

The tradable **universe** (index + ~12 pilot stocks) is defined in `config.yaml`
under `universe:`. Add tickers there to scale toward the full KSE-100.

## Architecture (3-layer data + decoupled live)
- **L1 bulk** Investing.com CSV (history) · **L2 daily** PSX DataPortal scraper ·
  **L3 live** PSX 60s scrape. Every ingested row passes the validation guard
  (reject zero/null/negative, range + duplicate checks) before storage.
- A **separate scheduler process** writes live values to SQLite; **Streamlit only
  reads** (it never scrapes or trains).
- **No leakage**: chronological 70/15/15 split, MinMaxScaler fit on **train only**,
  walk-forward, binomial significance test. **Naive baseline is mandatory** — every
  model is measured against it.
- **TimeGAN trains on Colab GPU** (`notebooks/03_timegan_colab.ipynb`), not locally.

```
ingest → validate → SQLite → features (indicators+sentiment, 30d windows)
       → split (no leakage) → models (naive/ARIMA/LSTM/TimeGAN) → signal → backtest → dashboard
```

## Quickstart (local)
Requires **Python 3.11** (TensorFlow 2.15 has no 3.12+/3.14 wheels).

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows ;  source .venv/bin/activate on Unix
pip install -r requirements.txt
cp .env.example .env              # APP_ENV=local

python -m src.pipeline.load_history         # REAL PSX DataPortal EOD history -> validate -> SQLite
python -m src.pipeline.build_features       # per-symbol indicators + windows
python -m src.pipeline.train                # train every symbol, per-symbol naive gate, persist
streamlit run app/Home.py                   # Binance-style dashboard (reads the DB)

# (synthetic fallback, no network: `python scripts/generate_sample_data.py`
#  then `python -m src.pipeline.load_bulk` instead of load_history)
```

Run the live loop in a **separate** terminal (writes to the DB; the dashboard reads):
```bash
python -m src.scheduler.runner
```

## Pipeline commands
| Command | Purpose |
|---|---|
| `python -m src.pipeline.load_history [SYMBOL]` | Load REAL PSX DataPortal EOD history through the guard — all symbols, or one (FR-1, FR-13) |
| `python -m src.pipeline.load_bulk [SYMBOL]` | Load local bulk CSVs through the guard (synthetic/offline fallback) |
| `python -m src.pipeline.ingest_daily` | Scrape + append latest trading day for every symbol (FR-2) |
| `python -m src.pipeline.poll_live` | Poll one live quote per symbol (FR-3) |
| `python -m src.pipeline.build_features` | Build per-symbol indicator + window features (FR-5/6) |
| `python -m src.pipeline.train [--symbol S]` | Train + evaluate ARIMA per symbol, log metrics, persist forecast/backtest |
| `python -m src.pipeline.predict_eod [--symbol S]` | Produce + log next-day forecasts & signals (FR-12) |
| `python -m src.pipeline.backfill_actuals` | Fill matured prediction actuals (FR-12) |
| `python -m src.pipeline.qa_predictions [--symbol S] [--json]` | QA gate: independently re-verify logged-prediction accuracy vs realized prices; exits non-zero on FAIL (FR-12) |
| `python -m src.pipeline.load_sectors` | Populate each symbol's sector from PSX (market-page filter) |
| `python -m src.pipeline.send_alerts` | Email watchlist Buy/Sell alerts (needs SMTP configured) |
| `python -m src.scheduler.runner` | Background scheduler: 60s live + daily ingest (R-8) |

**Auth & alerts config** (`config.yaml`): `auth` sets the failed-login lockout, idle
session timeout, and a registration on/off switch. Email alerts need
`notifications.smtp.host` set plus the env vars `SARMAYA_SMTP_USER` /
`SARMAYA_SMTP_PASS` (never commit credentials); without them, alerts stay in-app only.

## Model & honest targets
**One model per stock: ARIMA** (statsmodels), re-fit per symbol with its (p,d,q)
order chosen by a small AIC grid search. It drives that stock's dashboard
forecast/signal/backtest. ARIMA was selected because it was the **most accurate on
average** across the universe on directional accuracy. Targets: **55–62%**
directional accuracy, **4–6% MAPE**; **>68% on unseen data signals leakage**.

> **History note:** earlier builds trained a naive baseline, an LSTM, and a TimeGAN
> and served the per-symbol *champion*. That multi-model comparison was removed in
> favour of a single served model (ARIMA).

> **Scope note:** the original FSD scoped the KSE-100 *index only* (individual
> stocks were out of scope). This build extends it to **per-company** prediction
> with a Binance-style UI, keeping the index as a market overview.

## Testing
```bash
pytest -q
```
Covers the validation guard, indicators, the **leakage check** (scaler/window/
target), the **prediction-QA gate** (independent recompute of logged forecasts),
metrics + significance, signal thresholds, backtest math, auth (bcrypt), and the
scrapers (offline fixtures).

## Deployment
- **Local**: full system — scheduler (true 60s live) + DB + dashboard.
- **Streamlit Cloud**: installs `requirements-app.txt` (no TensorFlow); reads a
  hosted **Turso/libSQL** DB (`APP_ENV=cloud`). **GitHub Actions cron**
  (`.github/workflows/`) acts as the cloud scheduler. True 60s is local-only; cloud
  live is ~5-min best-effort ("near real-time"). Validate the libSQL pin first
  (plan §8).

## Layout
```
src/{config,db,ingestion,features,models,signal,evaluation,scheduler,pipeline}
app/                  Streamlit dashboard (Home + pages) + bcrypt auth
notebooks/            EDA, LSTM, TimeGAN-Colab
tests/                unit + leakage + naive-gate
docs/TECHNICAL_PLAN.md
```

## Disclaimer
Not financial advice. No guaranteed returns. Scraping respects each source's terms
and rate limits; public data, non-commercial academic use.
