import argparse
from time import perf_counter

import pandas as pd

from road_safety.modelling import (
    RESULTS_DIR,
    evaluate_baseline_cv,
    save_search_results,
    split_data,
    tune_glm,
    tune_lgbm,
)
from road_safety.preprocessing import PREPARED_DATA_PATH


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for model training."""
    parser = argparse.ArgumentParser(
        description="Train road collision severity models."
    )

    parser.add_argument(
        "--model",
        choices=["glm", "lgbm", "all"],
        default="all",
        help="Specify which model to train.",
    )

    return parser.parse_args()


def run_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> None:
    """Evaluate and save benchmark cross-validation results."""
    print("\nEvaluating benchmark using cross-validation...")

    baseline_results = evaluate_baseline_cv(X_train, y_train)

    print("\nBenchmark fold results:")
    print(baseline_results.to_string(index=False))

    print("\nBenchmark mean performance:")
    print(baseline_results.drop(columns="fold").mean())

    print("\nBenchmark standard deviations:")
    print(baseline_results.drop(columns="fold").std())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    baseline_results.to_csv(
        RESULTS_DIR / "baseline_cv_results.csv",
        index=False,
    )


def run_glm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> None:
    """Tune the GLM and save the optimal fitted pipeline."""
    print("\nTuning GLM hyperparameters...")

    start_time = perf_counter()

    search = tune_glm(X_train, y_train)

    elapsed_time = perf_counter() - start_time

    save_search_results(search, model_name="glm")

    best_index = search.best_index_
    best_log_loss = -search.best_score_
    best_deviance = 2 * best_log_loss
    best_roc_auc = search.cv_results_[
        "mean_test_roc_auc"
    ][best_index]

    print("\nGLM hyperparameter tuning complete.")
    print(f"Search time: {elapsed_time / 60:.2f} minutes")

    print("\nOptimal GLM hyperparameters:")
    print(search.best_params_)

    print("\nOptimal GLM cross-validation performance:")
    print(f"Mean log loss: {best_log_loss:.6f}")
    print(f"Mean deviance: {best_deviance:.6f}")
    print(f"Mean ROC-AUC: {best_roc_auc:.6f}")

    estimator = search.best_estimator_.named_steps["estimator"]

    print("\nOptimal GLM convergence diagnostics:")
    print(f"Iterations: {estimator.n_iter_}")
    print(f"Maximum iterations: {estimator.max_iter}")


def run_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> None:
    """Tune LightGBM and save the optimal fitted pipeline."""
    print("\nTuning LightGBM hyperparameters...")

    start_time = perf_counter()

    search = tune_lgbm(X_train, y_train)

    elapsed_time = perf_counter() - start_time

    save_search_results(search, model_name="lgbm")

    best_index = search.best_index_
    best_log_loss = -search.best_score_
    best_deviance = 2 * best_log_loss
    best_roc_auc = search.cv_results_[
        "mean_test_roc_auc"
    ][best_index]

    print("\nLightGBM hyperparameter tuning complete.")
    print(f"Search time: {elapsed_time / 60:.2f} minutes")

    print("\nOptimal LightGBM hyperparameters:")
    print(search.best_params_)

    print("\nOptimal LightGBM cross-validation performance:")
    print(f"Mean log loss: {best_log_loss:.6f}")
    print(f"Mean deviance: {best_deviance:.6f}")
    print(f"Mean ROC-AUC: {best_roc_auc:.6f}")

    estimator = search.best_estimator_.named_steps["estimator"]

    print("\nOptimal LightGBM diagnostics:")
    print(f"Number of boosting iterations: {estimator.n_iter_}")
    print(f"Number of fitted trees: {estimator.n_estimators_}")


def main() -> None:
    """Execute the selected model training workflow."""
    args = parse_args()

    data = pd.read_parquet(PREPARED_DATA_PATH)

    print(f"Dataset dimensions: {data.shape}")

    X_train, X_val, y_train, y_val = split_data(data)

    print(f"X_train: {X_train.shape}")
    print(f"X_val: {X_val.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_val: {y_val.shape}")

    print("\nTraining class proportions:")
    print(y_train.value_counts(normalize=True))

    print("\nValidation class proportions:")
    print(y_val.value_counts(normalize=True))

    assert X_train.index.intersection(X_val.index).empty
    assert X_train.index.equals(y_train.index)
    assert X_val.index.equals(y_val.index)
    assert len(X_train) + len(X_val) == len(data)

    print("\nSample split validation passed.")

    run_baseline(X_train, y_train)

    if args.model in ("glm", "all"):
        run_glm(X_train, y_train)

    if args.model in ("lgbm", "all"):
        run_lgbm(X_train, y_train)

    print(f"\nResults saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
