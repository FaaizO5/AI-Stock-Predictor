# Honest Accuracy-Ceiling Study — Can KSE-100 next-day direction be predicted?

**Question.** Could Sarmaya push the ~85 near-coin-flip stocks to higher directional
accuracy (the ask was 70%) *honestly* — without data leakage?

**Answer (evidence-based).** No. Across three independent experiments, the honest
ceiling for KSE-100 short-horizon direction is **~53–55%**. A displayed 70% on
unseen next-day data would be the signature of leakage — which is exactly why the
project keeps a `>68%` leakage alarm. This is consistent with **weak-form market
efficiency**: tomorrow's direction is close to a random walk.

All experiments use a **chronological split (no shuffling)**, causal features only,
and keep the `>68%` leakage alarm ON. Reproduce with `python scripts/accuracy_study.py`.

---

## Experiment 1 — Selective prediction (abstain when unsure)

Hypothesis: if we only "call" the most-confident forecasts (largest predicted move),
accuracy on those calls should rise. Measured on **17,036 held-out matured forecasts**.

| Coverage (calls made) | Directional accuracy |
|---|---|
| 100% (call everything) | 50.3% |
| top 50% | 50.0% |
| top 30% | 49.7% |
| top 20% | 49.8% |
| top 10% | 48.3% |
| top 5% | 49.0% |
| top 2% | 50.3% |

**Result: confidence carries no directional signal.** The most-confident calls are no
better than random. Selective prediction does not help here.

## Experiment 2 — Does trend/momentum predict at longer horizons?

Rule (no fitting): next `h`-day direction = sign of the past `h`-day return.

| Horizon | Momentum accuracy |
|---|---|
| 1 day | 50.1% |
| 5 days | 49.6% |
| 10 days | 50.5% |
| 20 days | 50.4% |
| **60 days (quarterly)** | **54.3%** |

**Result: only quarterly (60-day) momentum shows a small real edge (~54%).** Everything
shorter is a coin flip.

## Experiment 3 — Feature-based ML classifier (chronological, leakage-safe)

Pooled all symbols; 11 causal features (returns 1/5/20d, RSI, MACD histogram,
Bollinger width, volatility, price/SMA ratios, EMA ratio, volume change); up/down
target; `HistGradientBoostingClassifier`; chronological 70/30 split.

| Horizon | Always-up baseline | Momentum | **ML model** | Leakage flag |
|---|---|---|---|---|
| 1 day | 52.1% | 50.2% | **53.5%** | ok |
| 5 days | 50.2% | 49.2% | **50.8%** | ok |
| 20 days | 55.8% | 50.7% | **49.8%** | ok |

**Result: a proper ML model tops out at 53.5%.** At 20 days it is *beaten* by a naive
"market always goes up" rule — i.e. it has no genuine edge, only bull-market drift. No
run tripped the leakage alarm, confirming these are honest scores.

---

## Conclusion

- **Honest ceiling ≈ 53–55%.** The best honest signal found anywhere is quarterly
  momentum (54.3%) and a 1-day ML classifier (53.5%).
- **70% is not attainable honestly.** Any method that shows it on unseen next-day data
  is almost certainly leaking future information (the `>68%` alarm exists to catch this).
- This is a **valid, defensible result**: KSE-100 short-term direction is close to
  weak-form efficient. A rigorously demonstrated negative result is a legitimate
  research contribution — and far stronger than an unverifiable 70%.

## Implications for the product

The model is not a direction oracle, but it is not useless:
- It predicts **price levels** well (MAPE ~1–2%) → the **confidence ranges** are genuinely
  informative.
- **Quarterly momentum** has a small real edge → an honest "long-term outlook" is
  defensible, kept separate from the (mostly hidden) daily signal.
- The reliable product value is **ranges, volatility, transparency, a virtual portfolio,
  and education** — not "bet on tomorrow's direction."

Sarmaya's honesty features (hidden signals below the honest band, confidence ranges,
the live track record) are the correct response to this finding: the UI tells the truth
that the model itself establishes here.
