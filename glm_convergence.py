from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from road_safety.modelling import (
    RESULTS_DIR,
    build_glm_model,
    split_data,
)
from road_safety.preprocessing import PREPARED_DATA_PATH


def main() -> None:
    """Investigate convergence of the selected GLM."""
    data = pd.read_parquet(PREPARED_DATA_PATH)
    X_train, _, y_train, _ = split_data(data)

    original_model = joblib.load(
        RESULTS_DIR / "glm_model.joblib"
    )

    original_estimator = original_model.named_steps["estimator"]

    print("Original GLM:")
    print(f"Iterations: {original_estimator.n_iter_}")
    print(f"Maximum iterations: {original_estimator.max_iter}")

    revised_model = build_glm_model(
        C=0.01,
        l1_ratio=0.0,
    )

    revised_model.set_params(
        estimator__max_iter=5000
    )

    print("\nRefitting GLM with increased iteration limit...")

    start_time = perf_counter()
    revised_model.fit(X_train, y_train)
    elapsed_time = perf_counter() - start_time

    revised_estimator = revised_model.named_steps["estimator"]

    print("\nRevised GLM:")
    print(f"Iterations: {revised_estimator.n_iter_}")
    print(f"Maximum iterations: {revised_estimator.max_iter}")
    print(f"Training time: {elapsed_time:.2f} seconds")

    original_predictions = original_model.predict_proba(
        X_train
    )[:, 1]

    revised_predictions = revised_model.predict_proba(
        X_train
    )[:, 1]

    prediction_difference = np.abs(
        original_predictions - revised_predictions
    )

    coefficient_difference = np.abs(
        original_estimator.coef_ - revised_estimator.coef_
    )

    comparison = pd.DataFrame(
        {
            "original": [
                log_loss(y_train, original_predictions),
                roc_auc_score(y_train, original_predictions),
            ],
            "revised": [
                log_loss(y_train, revised_predictions),
                roc_auc_score(y_train, revised_predictions),
            ],
        },
        index=["log_loss", "roc_auc"],
    )

    print("\nTraining performance comparison:")
    print(comparison.to_string(float_format="%.10f"))

    print("\nPrediction differences:")
    print(f"Mean: {prediction_difference.mean():.10f}")
    print(f"Maximum: {prediction_difference.max():.10f}")

    if np.any(
        revised_estimator.n_iter_ >= revised_estimator.max_iter
    ):
        raise RuntimeError("Revised GLM failed to converge.")

    diagnostics = pd.DataFrame(
        {
            "original_max_iter": [original_estimator.max_iter],
            "original_iterations": [original_estimator.n_iter_[0]],
            "revised_max_iter": [revised_estimator.max_iter],
            "revised_iterations": [revised_estimator.n_iter_[0]],
            "original_log_loss": [
                log_loss(y_train, original_predictions)
            ],
            "revised_log_loss": [
                log_loss(y_train, revised_predictions)
            ],
            "original_roc_auc": [
                roc_auc_score(y_train, original_predictions)
            ],
            "revised_roc_auc": [
                roc_auc_score(y_train, revised_predictions)
            ],
            "mean_prediction_difference": [
                prediction_difference.mean()
            ],
            "max_prediction_difference": [
                prediction_difference.max()
            ],
            "mean_coefficient_difference": [
                coefficient_difference.mean()
            ],
            "max_coefficient_difference": [
                coefficient_difference.max()
            ],
            "refit_time_seconds": [elapsed_time],
        }
    )

    diagnostics.to_csv(
        RESULTS_DIR / "glm_convergence_results.csv",
        index=False,
    )

    joblib.dump(
        original_model,
        RESULTS_DIR / "glm_model_original.joblib",
    )

    joblib.dump(
        revised_model,
        RESULTS_DIR / "glm_model.joblib",
    )

    print("\nConverged GLM and diagnostics saved successfully.")

    print("\nCoefficient differences:")
    print(f"Mean: {coefficient_difference.mean():.10f}")
    print(f"Maximum: {coefficient_difference.max():.10f}")


if __name__ == "__main__":
    main()
