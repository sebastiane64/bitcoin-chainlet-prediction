# Bitcoin Chainlet Prediction — A Leakage-Safe Negative Result

![Tests](https://github.com/sebastiane64/bitcoin-chainlet-prediction/actions/workflows/ci.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Can blockchain "chainlet" activity predict next-day Bitcoin prices? With leakage-safe chronological validation, a naive persistence baseline, and a price-only ablation, the answer in this experiment was **no** — and this repo shows exactly how that was established.

**Stack:** Python · pandas · numpy · scikit-learn (`Ridge`, `StandardScaler` pipeline) · SHAP · matplotlib · pytest

<p align="center">
  <img src="assets/model_comparison.png" alt="Validation vs December 2017 test RMSE and Ridge alpha tuning curve" width="96%" />
</p>

## Headline results

| Model | Features | Best α (val) | Nov 2017 Val RMSE | Dec 2017 Test RMSE |
|---|---:|---:|---:|---:|
| **Naive persistence** *(tomorrow = today)* | — | — | `$358.9` | **`$1,095.1`** |
| **Price-lags-only Ridge** | 5 | `100` | `$344.8` | `$1,099.8` |
| **Chainlet + price-lag Ridge** | 807 | `1,000` | **`$344.0`** | `$1,120.4` |

- **Directional accuracy (chainlet model, Dec 2017):** `51.6%` (`16 / 31` days).
- **RMSE as % of mean December price:** `7.4%`.
- **Key finding:** Chainlet features looked marginally better during November validation (`$344.0` vs. `$358.9` naive), then **underperformed both baselines** out-of-sample in December's volatility regime (`$1,120.4` vs. `$1,095.1` naive).

<p align="center">
  <img src="assets/actual_vs_predicted_dec2017.png" alt="Actual vs predicted Bitcoin price in December 2017" width="49%" />
  <img src="assets/shap_dec01_2017.png" alt="SHAP waterfall explanation for December 1, 2017" width="49%" />
</p>

## Methodology

- **Target:** next-day price *change*, added back to today's price — not the price level, which flatters error metrics in trending series.
- **Features:** 801 chainlet amount/occurrence variables (`401` `_amo`, `400` `_occ` after removing 1 exact duplicate column) + current price and calendar-day price lags (`1`, `2`, `3`, `7` days) → `807` final features.
- **Chronological split & leakage checks:** train `< 2017-11-01` (`2,325` rows), validation `Nov 2017` (`30` rows), untouched test `Dec 2017` (`31` rows). Regularization strength `α` chosen on validation only; `date`, `year`, `day`, `target`, and `target_date` prohibited as model inputs. Reusable validation assertions live in [`src/chainlet_eval/validation.py`](src/chainlet_eval/validation.py) with unit tests in [`tests/test_validation.py`](tests/test_validation.py).
- **Baselines & ablation:** naive persistence and a 5-feature price-only Ridge isolate whether chainlets add signal beyond recent prices. They didn't.
- **Interpretability:** SHAP linear explanations for Dec 1, Dec 15, and Dec 31, 2017 (all saved in [`assets/`](assets/)) show the `3:5` chainlet dominated individual forecasts — reported alongside, not instead of, aggregate out-of-sample error.

## Repository layout

```text
├── src/chainlet_eval/                # Leakage-safety guards, feature filtering & metric helpers
├── tests/                            # Unit tests verifying split/horizon/feature checks (pytest)
├── assets/                           # Exported notebook plots + validation/test comparison chart
├── bitcoin_chainlet_prediction.ipynb # Complete executed experiment notebook
├── requirements.txt                  # Runtime and test dependencies
└── .github/workflows/ci.yml          # Automated pytest workflow
```

## Quickstart & tests

1. **Run leakage-safety & metric unit tests (no dataset files required):**
   ```bash
   pip install pytest
   pytest -v
   ```
2. **Re-run the notebook:** Place `pricedBitcoin2009-2018.csv`, `AmoChainletsInTime.txt`, and `OccChainletsInTime.txt` in the repo root, install `requirements.txt`, and run [`bitcoin_chainlet_prediction.ipynb`](bitcoin_chainlet_prediction.ipynb). *(Raw dataset files are not redistributed in this repo.)*

## Takeaway

807 features and a regularized model lost to "tomorrow equals today." The value of the project is the evaluation discipline: without the baseline, ablation, and clean holdout period, the validation numbers alone would have told a flattering and wrong story.

## Related projects

- [sec-8k-llm-extraction](https://github.com/sebastiane64/sec-8k-llm-extraction) — LLM extraction pipeline with deterministic evidence-grounded QA across 200 SEC 8-K filings
- [sec-13f-institutional-ownership](https://github.com/sebastiane64/sec-13f-institutional-ownership) — Reconstructing institutional ownership % from SEC Form 13F XML & XBRL with SHA-256 provenance

## About

Built by **Sebastian Esteban** — licensed Florida insurance agent (2-20) with an MS in Financial Technology (UCF) and BS in Statistics (Actuarial Science & Mathematics minors). Focused on risk/insurance analytics, AI quality assurance, and auditable financial data pipelines.
