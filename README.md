# Standby Driver Demand Forecasting · Case Study (CRISP-DM)

Case study · Module *Model Engineering (DLMDWME01)* · M.Sc. Data Science · IU International University of Applied Sciences (2026)

> *Original title (German):* Automatisierung des Bereitschaftsdienstplans für Einsatzfahrer mithilfe eines Vorhersagemodells

A rescue service keeps a **fixed number of 90 standby drivers every day**, regardless of the real demand. This leads to costly overcapacity on quiet days and to shortages on peak days. The goal of this case study is a machine learning model that forecasts the **daily standby demand (`sby_need`) for the whole next month**, delivered by the 15th of the current month, as required by the planning process.

## Key results

Test set: chronological hold-out (last 20 % of the data, October 2018 to May 2019).

| Model | MAE | RMSE | Activation rate (%) | Shortage days (%) |
|---|---|---|---|---|
| **Gradient Boosting** | **4.59** | **12.39** | **95.9** | **15.2** |
| XGBoost | 8.59 | 25.74 | 86.2 | 23.8 |
| Baseline: historical monthly average | 54.19 | 109.43 | 11.7 | 29.0 |
| Baseline: fixed 90 drivers (current process) | 96.09 | 112.40 | 44.3 | 21.2 |

- **Activation rate:** share of the standby drivers that are actually needed. It rises from 44.3 % to **95.9 %**.
- **Shortage days:** share of days with too few standby drivers. It falls from 21.2 % to **15.2 %**.
- **Explainability (SHAP):** the number of emergency calls is by far the strongest driver, followed by the long-term trend (`year`, `n_duty`) and seasonal features.

| Model comparison on the test set | Global ranking (all metrics combined) |
|---|---|
| ![Models comparison](reports/figures/06_models_comparison_test.png) | ![Global ranking](reports/figures/07_global_ranking.png) |

## Approach (CRISP-DM)

1. **Business understanding:** translation of the planning problem into data mining goals with technical metrics (MAE, RMSE) and business metrics (activation rate, shortage days).
2. **Data understanding:** 1,152 daily observations (April 2016 to May 2019): sick leave (`n_sick`), emergency calls (`calls`), drivers on duty (`n_duty`), standby drivers (`n_sby`), standby demand (`sby_need`) and extra drivers activated (`dafted`).
   - quality checks: no missing values, no duplicates, complete daily frequency
   - `dafted` removed to avoid **target leakage** (it is derived from `sby_need`), `n_sby` removed (constant)
   - EDA: highly right-skewed target, outliers kept as real extreme events (IQR), strong seasonality
3. **Data preparation:** calendar and seasonal features (day of week, day, month, year, weekend, season).
4. **Modeling:** chronological 80/20 split, two baselines, `GradientBoostingRegressor` and `XGBRegressor`; predictions clipped at zero.
5. **Evaluation:** technical and business metrics, overfitting check on the training set, global model ranking, **SHAP** analysis.
6. **Deployment:** a two-stage monthly planning function `create_monthly_planning(year, month)`:
   - stage 1: separate models forecast calls and sick leave for the target month from calendar features only
   - stage 2: these forecasts feed the main model, which returns a daily plan `Planned_Standby_Drivers` with a safety margin
   - example: for July 2018 (planned on 15 June 2018), the plan averages **44 standby drivers per day instead of a fixed 90**

![SHAP feature importance](reports/figures/08_shap_gradient_boosting.png)

## Limitations and next steps

- The test metrics above use the *observed* calls and sick leave. In the deployed two-stage process, these inputs are forecasts, so the real-world error will be higher. The intermediate models reach an MAE of 972 calls and 9.4 sick-leave cases.
- Useful additional data: weather, public and school holidays, flu and infection indicators, large events.
- Next steps: pilot run in parallel with the current plan, a simple GUI (e.g. Streamlit) for planners, monthly monitoring and retraining.

## Repository structure

```
standby-driver-demand-forecasting/
├── data/                  # place sickness_table.csv here (not included)
├── notebooks/
│   └── standby_forecasting.ipynb   # full CRISP-DM workflow
├── reports/
│   └── figures/           # figures from the case study report
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

```bash
git clone https://github.com/<your-username>/standby-driver-demand-forecasting.git
cd standby-driver-demand-forecasting
pip install -r requirements.txt
# copy sickness_table.csv into data/
jupyter notebook notebooks/standby_forecasting.ipynb
```

**Data:** the dataset `sickness_table.csv` was provided for the university module and is therefore not published here.

**Notes on the code:** the code comes from the appendix of the case study report (originally a PyCharm script with `#%%` cells). It was only cleaned for readability. `fillna(method="ffill")` was replaced by `.ffill()` for compatibility with current pandas versions. The results shown above are those of the original report.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · SHAP · Matplotlib · seaborn · Jupyter

## Author

**Rodrigue Ndountio Fomena** · M.Sc. Data Science · M.Sc. Geosciences
[LinkedIn](https://www.linkedin.com/in/rodrigue-ndountio-fomena-26895428/)
