# Olist Late Delivery Risk & SLA Prediction

Live app: [Open the Streamlit app](https://checkout-time-sla-risk-engine-fdwekq38du6hzykjwgylfp.streamlit.app/)

I built this project using the public [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (2016–2018) to predict at checkout time whether an order will arrive past its estimated delivery date, and to test whether a quantile regression model can suggest more reliable delivery windows.

The project lives across PostgreSQL (for joining the 9 raw CSV tables cleanly), Python notebooks (for cleaning, EDA, modeling, and an error-audit upgrade), a small set of `pytest` checks, and a Streamlit app.

## What the data shows

Out of 99,441 total orders loaded into PostgreSQL, 96,470 were delivered with valid timestamps, and 6.77% arrived late (comparing calendar dates rather than raw timestamps, since Olist stores estimated dates at midnight).

Late deliveries hurt ratings sharply: on-time or early orders average 4.29/5, while orders 4–7 days late average 2.11/5. To check whether that drop was just caused by heavier or longer-distance orders scoring worse on their own, I ran an OLS regression controlling for Haversine distance, package weight, price, interstate routing, and product category. The estimated penalty barely moved, from -2.02 stars naively to -1.99 stars (95% CI: [-2.02, -1.96], p < 0.001).

Two other patterns shaped how I set up modeling:
- Late orders actually traveled about 103 km farther (median 529.95 km vs. 426.41 km) while having slightly shorter promised windows (22.48 vs. 23.27 days).
- Delay rates spiked sharply in Nov 2017 (12.40%) and Mar 2018 (18.96%), then dropped to 4.40% in May–Aug 2018. That meant a random train/test split would leak crisis months across sets, so I used chronological splits instead.

![Average review score by delivery delay](reports/figures/01_delay_vs_reviews.png)
![Monthly order volume and late delivery rate](reports/figures/03_monthly_trend.png)

## Data pipeline and what I fixed on the second pass

Raw tables are loaded into a local PostgreSQL database (`src/load_to_postgres.py`) and joined into `master_orders` using `sql/build_master_table.sql`. I aggregated geolocation, order items, payments, and reviews inside CTEs before joining, then checked `COUNT(*) = COUNT(DISTINCT order_id) = 99,441` so duplicate zip codes or multi-item orders did not inflate row counts.

Before modeling, I dropped post-checkout columns (`order_approved_at`, carrier/customer delivery dates, `delay_days`, and review fields) so the model only sees information available when a buyer checks out.

My first modeling pass (`notebooks/03_modeling_and_shap.ipynb`) caught two flaws when I inspected the SHAP plot and code:
1. `purchase_month` pushed almost every May–Aug 2018 prediction downward relative to the busier training months, making the model lean on calendar effects instead of logistics features.
2. Computing each seller's historical late rate across the whole training fold leaked future and self outcomes back into training rows.

In `notebooks/04_rigorous_upgrade.ipynb`, I dropped calendar-month features and rebuilt seller history causally using `searchsorted` so an order placed at time `t` only sees prior orders from that seller that were already delivered before `t`, smoothed with Bayesian averaging (`m = 10`). I kept the earlier notebook in the repo so the progression is visible.

## Results

Instead of relying on accuracy (which would be 95.6% for a constant "on-time" guess on the May–Aug 2018 holdout), I tracked ROC-AUC, PR-AUC, and lift across three chronological cutoffs:

| Fold | Test orders | Late % | Model | ROC-AUC | PR-AUC | PR lift vs. random |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| Nov 2017 | 7,288 | 12.40% | Logistic Regression (balanced) | 0.6275 | 0.1799 | 1.45x |
| Nov 2017 | 7,288 | 12.40% | XGBoost (regularized) | 0.6326 | 0.1872 | 1.51x |
| Nov 2017 | 7,288 | 12.40% | LightGBM (regularized) | 0.6347 | 0.1884 | 1.52x |
| Mar 2018 | 7,003 | 18.96% | Logistic Regression (balanced) | 0.6918 | 0.3441 | 1.81x |
| Mar 2018 | 7,003 | 18.96% | XGBoost (regularized) | 0.7140 | 0.3651 | 1.93x |
| Mar 2018 | 7,003 | 18.96% | LightGBM (regularized) | 0.7124 | 0.3591 | 1.89x |
| May–Aug 2018 | 25,352 | 4.40% | Logistic Regression (balanced) | 0.6873 | 0.0896 | 2.04x |
| May–Aug 2018 | 25,352 | 4.40% | XGBoost (regularized) | 0.6375 | 0.0763 | 1.73x |
| May–Aug 2018 | 25,352 | 4.40% | LightGBM (regularized) | 0.6381 | 0.0756 | 1.72x |

Tree models did slightly better during the high-delay surges (Nov 2017 and Mar 2018), while balanced Logistic Regression generalized better on the quieter May–Aug 2018 window (95% bootstrap CI for ROC-AUC: [0.6720, 0.7020]; PR-AUC: [0.0811, 0.1020]).

### Triage performance on May–Aug 2018 (Logistic Regression)

| Top flagged % | Orders reviewed | Late orders caught | Precision@K | Recall@K | Lift |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 5% | 1,267 | 151 | 11.9% | 13.5% | 2.71x |
| 10% | 2,535 | 262 | 10.3% | 23.5% | 2.35x |
| 20% | 5,070 | 440 | 8.7% | 39.5% | 1.97x |
| 30% | 7,605 | 583 | 7.7% | 52.3% | 1.74x |

![Cumulative gains curve on May–Aug 2018](reports/figures/05_cumulative_gains.png)
![Calibration curve on May–Aug 2018](reports/figures/06_calibration_curve.png)

### Dynamic SLA experiment (p90 quantile regression)

As a second angle, I trained a LightGBM quantile regressor (`alpha=0.90`) to predict transit time directly without seeing Olist's own estimate. On the May–Aug 2018 test set, it reached 96.4% coverage with a 20.7-day median window, compared to Olist's 93.8% coverage with a 20.4-day median window. Because training included the 2017–2018 delay spikes, the p90 model runs a bit conservative during calmer months.

## Limitations

- For multi-seller orders (1.32% of delivered orders), the SQL join picks `MIN(seller_id)` rather than modeling at the individual shipment level.
- Missing review scores are higher for late orders (2.34%) than on-time orders (0.55%), which may slightly bias the review-penalty estimate.
- I looked at May–Aug 2018 during the initial pass before dropping `purchase_month`, so only Nov 2017 and Mar 2018 are completely untouched windows in the upgraded run.
- Because the classifier uses `class_weight="balanced"`, raw outputs work better for ranking risk than as true probabilities.

## Project structure

- `src/load_to_postgres.py` – loads raw Kaggle CSVs into PostgreSQL
- `src/features.py` – shared Haversine distance function and feature/leakage lists
- `sql/build_master_table.sql` – CTE-based order-level join
- `notebooks/` – EDA (`01`), feature engineering (`02`), initial baseline + SHAP (`03`), and causal/rolling-origin upgrade (`04`)
- `models/` – saved Logistic Regression classifier, LightGBM p90 regressor, and lookup tables
- `tests/test_pipeline.py` – basic checks on Haversine math, unique `order_id`, and leakage guards
- `app.py` – Streamlit interface using saved seller and state lookups

## Running locally

1. Install dependencies: `pip install -r requirements.txt` (plus `pytest`, `matplotlib`, `seaborn`, `statsmodels`, and `psycopg2-binary` if re-running notebooks and database ingestion).
2. Download the Olist CSV files from Kaggle into `data/raw/`.
3. Set up a PostgreSQL database named `olist_db` (I ran it locally on port 5433), set your password in `DB_PASS`, run `python src/load_to_postgres.py`, then execute `sql/build_master_table.sql`.
4. Run notebooks `01` through `04` in order.
5. Run checks with `python -m pytest -v` and launch the app with `streamlit run app.py`.
