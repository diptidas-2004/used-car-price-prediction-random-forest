from pathlib import Path
from src.train import run_pipeline


def test_used_car_rf_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    assert results["tuned_metrics"]["r2"] >= 0.90
    assert results["tuned_metrics"]["oob_r2"] >= 0.88

    for fname in [
        "metrics.json",
        "mdi_feature_importance.csv",
        "permutation_importance.csv",
        "price_eda_trends.png",
        "feature_and_permutation_importance.png",
        "actual_vs_predicted_residuals.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
