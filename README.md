# Used Car Price Prediction using Random Forest Regressor

> **Data Science Masterclass — Project 3**

Predicting used car resale prices using **Random Forest Regression** with Out-of-Bag (`oob_score=True`) generalization estimates, `RandomizedSearchCV` hyperparameter optimization, Mean Decrease in Impurity (MDI), and Permutation Feature Importance.

## Dataset Overview
- **File:** `data/used_cars.csv` (3,000 vehicles, 14 attributes)
- **Target:** `selling_price_lakhs` (INR Lakhs)
- **Features:** `brand`, `segment`, `car_age`, `km_driven`, `fuel_type`, `transmission`, `owner_type`, `seller_type`, `engine_cc`, `max_power_bhp`, `mileage_kmpl`, `seats`

## Verified Model Results

- **Best Hyperparameters:** `n_estimators = 350`, `max_depth = 24`, `max_features = 0.6`, `min_samples_split = 2`, `min_samples_leaf = 1`
- **4-Fold CV R²:** `0.96604`
- **Top 5 Permutation Features:** `brand`, `car_age`, `max_power_bhp`, `km_driven`, `transmission`

| Model | Test RMSE (Lakhs) | Test MAE (Lakhs) | MAPE (%) | Test R² | OOB R² |
|---|---:|---:|---:|---:|---:|
| Baseline Random Forest | 1.2453 | 0.6668 | 11.36% | 0.96940 | 0.95924 |
| **Tuned Random Forest** | **1.1755** | **0.6458** | **11.00%** | **0.97273** | **0.97013** |

## Visualizations

![Price Trends EDA](outputs/price_eda_trends.png)
![Feature and Permutation Importance](outputs/feature_and_permutation_importance.png)
![Actual vs Predicted and Residuals](outputs/actual_vs_predicted_residuals.png)

## Project Structure

```text
├── data/used_cars.csv
├── notebooks/used_car_price_random_forest.ipynb
├── outputs/
│   ├── metrics.json
│   ├── mdi_feature_importance.csv
│   ├── permutation_importance.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
---

## My GitHub Profile

GitHub: https://github.com/diptidas-2004

