"""Used Car Price Prediction using Random Forest Regressor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sns.set_theme(style="whitegrid", palette="deep")


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 5),
    }


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "used_cars.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=["selling_price_lakhs", "model_year"])
    y = df["selling_price_lakhs"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    # 1. Baseline Random Forest with OOB evaluation
    baseline_rf = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("rf", RandomForestRegressor(n_estimators=100, oob_score=True, random_state=42, n_jobs=-1)),
        ]
    )
    baseline_rf.fit(X_train, y_train)
    baseline_pred = baseline_rf.predict(X_test)
    baseline_metrics = evaluate_regression(y_test.to_numpy(), baseline_pred)
    baseline_metrics["oob_r2"] = round(float(baseline_rf.named_steps["rf"].oob_score_), 5)

    # 2. Hyperparameter Tuning with RandomizedSearchCV
    tune_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("rf", RandomForestRegressor(oob_score=True, random_state=42, n_jobs=-1)),
        ]
    )
    param_dist = {
        "rf__n_estimators": [150, 250, 350],
        "rf__max_depth": [12, 18, 24, None],
        "rf__min_samples_split": [2, 4, 8],
        "rf__min_samples_leaf": [1, 2, 4],
        "rf__max_features": [0.6, 0.8, 1.0],
    }
    search = RandomizedSearchCV(
        tune_pipe,
        param_distributions=param_dist,
        n_iter=12,
        cv=4,
        scoring="r2",
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    tuned_pred = best_model.predict(X_test)
    tuned_metrics = evaluate_regression(y_test.to_numpy(), tuned_pred)
    tuned_metrics["oob_r2"] = round(float(best_model.named_steps["rf"].oob_score_), 5)

    # Feature importance (MDI + Permutation on raw columns)
    rf_step = best_model.named_steps["rf"]
    prep_step = best_model.named_steps["prep"]
    encoded_names = [n.replace("num__", "").replace("cat__", "") for n in prep_step.get_feature_names_out()]
    mdi_df = pd.DataFrame({"feature": encoded_names, "mdi_importance": rf_step.feature_importances_}).sort_values(
        "mdi_importance", ascending=False
    )
    mdi_df.to_csv(out_dir / "mdi_feature_importance.csv", index=False)

    perm = permutation_importance(best_model, X_test, y_test, n_repeats=8, random_state=42, n_jobs=-1)
    perm_df = pd.DataFrame(
        {"feature": X_test.columns, "perm_importance": perm.importances_mean, "std": perm.importances_std}
    ).sort_values("perm_importance", ascending=False)
    perm_df.to_csv(out_dir / "permutation_importance.csv", index=False)

    # Plot 1: EDA Price Trends
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(data=df, x="car_age", y="selling_price_lakhs", hue="segment", alpha=0.55, ax=axes[0])
    axes[0].set_title("Used Car Price Depreciation by Age & Segment")
    axes[0].set_xlabel("Car Age (Years)")
    axes[0].set_ylabel("Selling Price (INR Lakhs)")

    brand_order = df.groupby("brand")["selling_price_lakhs"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="brand", y="selling_price_lakhs", order=brand_order, hue="brand", legend=False, palette="Set3", ax=axes[1])
    axes[1].set_title("Selling Price Distribution Across Brands")
    axes[1].set_ylabel("Selling Price (INR Lakhs)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_dir / "price_eda_trends.png", dpi=150)
    plt.close(fig)

    # Plot 2: Feature & Permutation Importance
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    top_mdi = mdi_df.head(12).iloc[::-1]
    axes[0].barh(top_mdi["feature"], top_mdi["mdi_importance"], color="#1f77b4")
    axes[0].set_title("Top 12 Encoded Features (MDI Importance)")
    axes[0].set_xlabel("Mean Decrease in Impurity")

    top_perm = perm_df.iloc[::-1]
    axes[1].barh(top_perm["feature"], top_perm["perm_importance"], xerr=top_perm["std"], color="#2ca02c")
    axes[1].set_title("Permutation Importance on Test Set (Raw Features)")
    axes[1].set_xlabel("Decrease in R² Score")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_and_permutation_importance.png", dpi=150)
    plt.close(fig)

    # Plot 3: Actual vs Predicted & Residuals
    residuals = y_test.to_numpy() - tuned_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test, tuned_pred, alpha=0.55, color="#9467bd", edgecolor="white", linewidth=0.3)
    lims = [min(y_test.min(), tuned_pred.min()), max(y_test.max(), tuned_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.6)
    axes[0].set_title(f"Actual vs Predicted Price (R² = {tuned_metrics['r2']:.4f})")
    axes[0].set_xlabel("Actual Price (Lakhs)")
    axes[0].set_ylabel("Predicted Price (Lakhs)")

    axes[1].scatter(tuned_pred, residuals, alpha=0.55, color="#ff7f0e", edgecolor="white", linewidth=0.3)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_title("Residuals vs Predicted Price")
    axes[1].set_xlabel("Predicted Price (Lakhs)")
    axes[1].set_ylabel("Residual (Lakhs)")
    fig.tight_layout()
    fig.savefig(out_dir / "actual_vs_predicted_residuals.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "best_params": search.best_params_,
        "cv_best_r2": round(float(search.best_score_), 5),
        "baseline_metrics": baseline_metrics,
        "tuned_metrics": tuned_metrics,
        "top_5_permutation_features": perm_df.head(5)["feature"].tolist(),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Summary:")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_pipeline()
