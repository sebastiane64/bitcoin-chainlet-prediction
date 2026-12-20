# Bitcoin Chainlet Prediction — A Leakage-Safe Negative Result

Can blockchain "chainlet" activity predict next-day Bitcoin prices? With leakage-safe chronological validation, a naive baseline, and a price-only ablation, the answer in this experiment was **no** — and this repo shows exactly how that was established.

**Headline result (December 2017 test period):**

| Model | RMSE |
|---|---:|
| Naive persistence (tomorrow = today) | $1,095 |
| Price-lags-only Ridge | $1,100 |
| Chainlet + price-lag Ridge (807 features) | $1,120 |

Directional accuracy of the chainlet model: 51.6% (16/31 days). The chainlet features looked marginally useful in November validation and did not generalize into December's volatility regime.

**Stack:** Python · pandas · scikit-learn (Ridge, StandardScaler pipeline) · SHAP · matplotlib

## Methodology

- **Target:** next-day price *change*, added back to today's price — not the price level, which flatters error metrics in trending series.
- **Features:** 801 chainlet amount/occurrence variables + price lags (1/2/3/7 days); constant/duplicate features removed on training data only.
- **Validation:** strictly chronological split (train < Nov 2017, validation Nov, test Dec). Regularization strength chosen on validation only; December untouched until final evaluation. Date/year/day prohibited as inputs, with assertion checks for leakage and one-day horizon alignment.
- **Baselines & ablation:** naive persistence and a price-only Ridge isolate whether chainlets add information beyond recent prices. They didn't.
- **Interpretability:** SHAP explanations for individual test predictions (the 3:5 chainlet dominated), reported alongside — not instead of — the aggregate error comparison.

## Takeaway

807 features and a regularized model lost to "tomorrow equals today." The value of the project is the evaluation discipline: without the baseline, ablation, and clean test period, the validation numbers alone would have told a flattering and wrong story.
