# AI-Driven Market Forecasting — PSX KSE-100 with GANs

Final Year Project: forecast the next-day KSE-100 index level using a multi-source
data pipeline, baselines (naive, ARIMA), an LSTM, and a TimeGAN, then derive a
Buy/Hold/Sell signal and backtest it against buy-and-hold. A Streamlit dashboard
serves forecasts, a near-real-time live view, sentiment, accuracy history, and an
analyst model comparison.

Built to the spec in [`PSX_GANs_FYP_Specification.md`](PSX_GANs_FYP_Specification.md)
and the blueprint in [`docs/TECHNICAL_PLAN.md`](docs/TECHNICAL_PLAN.md).

> **Not financial advice.** Academic forecasting tool; predictions are probabilistic
> and may be wrong. Live view is "near real-time" (1-minute refresh), not tick-by-tick.

## ⚠️ Data note — synthetic placeholder
`data/raw/investing_kse100.csv` is **synthetic placeholder data** (see
`scripts/generate_sample_data.py`) so the full pipeline runs end-to-end before the
real export is available. It uses an AR(1) momentum process so the models have
learnable structure (a pure random walk is unbeatable by design — directional
accuracy pinned at 50%). **For thesis results, replace it with the real
Investing.com export** (Karachi 100 → Historical Data → max range → Download Data)
and re-run from "Quickstart".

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

python scripts/generate_sample_data.py     # placeholder data (skip if using real CSV)
python -m src.pipeline.load_bulk            # L1 -> validate -> SQLite
python -m src.pipeline.build_features       # indicators + windows -> data/processed
python -m src.pipeline.train                # train, compare, naive gate, persist outputs
streamlit run app/Home.py                   # dashboard (reads the DB)
```

Run the live loop in a **separate** terminal (writes to the DB; the dashboard reads):
```bash
python -m src.scheduler.runner
```

## Pipeline commands
| Command | Purpose |
|---|---|
| `python -m src.pipeline.load_bulk` | Load L1 bulk CSV through the validation guard (FR-1, FR-13) |
| `python -m src.pipeline.ingest_daily` | Scrape + append latest trading day (FR-2) |
| `python -m src.pipeline.poll_live` | Poll one live quote (FR-3) |
| `python -m src.pipeline.build_features` | Build indicator + window features (FR-5/6) |
| `python -m src.pipeline.train` | Train all models, comparison table, naive gate, persist |
| `python -m src.pipeline.predict_eod` | Produce + log the next-day forecast & signal (FR-12) |
| `python -m src.pipeline.backfill_actuals` | Fill matured prediction actuals (FR-12) |
| `python -m src.scheduler.runner` | Background scheduler: 60s live + daily ingest (R-8) |

## Models & honest targets
LSTM-first, GAN-second. The **champion** model (highest directional accuracy that
beats naive) drives the dashboard forecast/signal/backtest. Targets: **55–62%**
directional accuracy, **4–6% MAPE**; **>68% on unseen data signals leakage**.
TimeGAN is the research contribution — the *comparison* is the thesis point,
whether or not it wins.

## Testing
```bash
pytest -q
```
Covers the validation guard, indicators, the **leakage check** (scaler/window/
target), the **naive-baseline gate** logic, metrics + significance, signal
thresholds, backtest math, auth (bcrypt), and the scrapers (offline fixtures).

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
