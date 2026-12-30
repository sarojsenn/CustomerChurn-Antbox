# Customers worth saving (Online Retail II)

## Run it (Python 3.12+, VS Code terminal)
    python -m venv .venv
    .venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python -m src.pipeline          # rebuilds data/processed and reports (a few minutes)
    python -m pytest
    streamlit run app/streamlit_app.py

The raw file goes in `data/raw/online_retail_II.xlsx` (UCI Online Retail II; not committed to git).

## Where each step lives
| Step | Code | Output |
|---|---|---|
| Clean and reconcile | src/clean.py | data/processed/, reports/data_quality.csv |
| Features and labels | src/features.py | (built in memory per cutoff) |
| Backtest and models | src/pipeline.py | reports/model_metrics.csv, leakage_checks.csv, reliability.png |
| Targeting | src/policy.py | reports/policy_results.csv, test_predictions.csv |
| App | app/streamlit_app.py | reads reports/ only |

## A. Cleaning
1,067,371 rows in. Raw revenue 19,287,251 = kept sales 16,760,266 + kept cancellations -703,310 + removed rows 3,230,295 (by reason in data_quality.csv). Clean net revenue: 16,056,956.

- Missing IDs: removed from the customer data (2.47M revenue that cannot be attributed to anyone).
- Cancellations (C prefix or negative quantity): kept, dated when they happened, and netted only from that date.
- Wholesale: kept and log-transformed. The top 1% of customers hold 31% of identified net revenue.
- Several countries: 12 customers; main_country is the most frequent one.
- Q4 seasonality: average monthly revenue is about 848k in Oct-Dec against 591k otherwise (identified customers).
- Also removed: the 1-9 Dec 2010 overlap between sheets, exact duplicates, non-product codes (postage, fees, manual), prices of 0 or less.
- Assumption: exact duplicate lines are recording errors. They could be real repeat scans.

## B. Backtest and leakage
Cutoffs are 90 days apart (Sep 2010 to Sep 2011), so label horizons never overlap. Each test window trains only on earlier cutoffs.

- **Active** = at least one purchase in the 180 days before the cutoff, one-order and repeat customers alike. Longer silence is treated as already gone.
- **Churn** = no purchase invoice in the next 90 days.
- **Late cancellations**: features use only rows dated before the cutoff. An order cancelled later still looks valid, because that is what was known on the day. Removing it would use the future.
- **Proof**: for every test window the pipeline asserts that features are identical after deleting all rows from the cutoff onward, and that training labels end on or before the test cutoff. tests/ covers the same with a late cancellation.

## C. Churn model (out of time, every window)
| Test cutoff | PR-AUC base / model | ROC-AUC base / model | Brier base / model |
|---|---|---|---|
| 2010-12-14 | 0.776 / 0.832 | 0.670 / 0.769 | 0.275 / 0.265 |
| 2011-03-14 | 0.708 / 0.786 | 0.685 / 0.771 | 0.224 / 0.194 |
| 2011-06-12 | 0.631 / 0.748 | 0.653 / 0.770 | 0.235 / 0.195 |
| 2011-09-10 | 0.527 / 0.639 | 0.656 / 0.757 | 0.244 / 0.202 |

Baseline: logistic fit on recency only. Model: L2 logistic regression. The model wins in all four windows. PR-AUC moves with the churn rate (65% down to 38%), so compare within a row.

## D. Targeting (budget 5,000, cost 15, margin 30%, save rate 25%)
| Test cutoff | A recency | B churn only | C expected value |
|---|---|---|---|
| 2010-12-14 | -4,995 | -3,755 | 18,184 |
| 2011-03-14 | -4,995 | -4,586 | 4,319 |
| 2011-06-12 | -4,995 | -3,617 | 9,780 |
| 2011-09-10 (final test) | -4,995 | -4,565 | 4,493 (95% CI 2,648 to 6,583) |

Net profit = actual churn x save rate x margin x last-90-day spend - cost.

**Why A loses everything:** its picks have been silent for over 90 days, so their last-90-day spend is 0 under the brief's definition. To check this is not the only reason C wins, the final window was rerun on customers with a purchase in the last 90 days: A = -1,858, B = -1,512, C = 4,493.

### Recommendation
Use the expected value policy. On the last test window, a 5,000 budget on 333 customers would have returned about 4,500 net profit (95% interval 2,600 to 6,600), assuming a 25% save rate. The biggest risk is that this save rate has never been measured, and about half the profit comes from just 10 customers, so run a randomised holdout test before scaling.

## Limitations
- Save rate is assumed. This predicts who leaves, not who an offer would persuade.
- Customers silent for 90 to 180 days have expected spend 0, so policy C never targets them.
- The data is in GBP while the brief quotes costs in dollars; no conversion is applied.
- Only one Q4 is available for training at the final test, and the first window trains on a single cutoff.
- The bootstrap interval covers which customers were targeted, not model or save-rate uncertainty.
- A purchase later fully cancelled still counts as retained.
- Stretch items other than the bootstrap intervals are not done.

## Deploy
1. Push this folder to a public GitHub repo (keep reports/ committed).
2. On share.streamlit.io choose the repo, main file `app/streamlit_app.py`, Python 3.12.
3. Open both links in a private window to confirm no login is needed.
