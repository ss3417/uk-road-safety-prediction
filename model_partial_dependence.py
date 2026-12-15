from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from road_safety.evaluation import evaluate_predictions
from road_safety.interpretability import (
    build_partial_dependence_grid,
    calculate_partial_dependence,
)
from road_safety.modelling import (
    RANDOM_STATE,
    RESULTS_DIR,
    split_data,
)
from road_safety.preprocessing import PREPARED_DATA_PATH


N_FEATURES = 5
REFERENCE_SIZE = 10_000
GRID_RESOLUTION = 50


def main() -> None:
    """Calculate partial dependence for both fitted models."""
    glm_path = RESULTS_DIR / "glm_model.joblib"
    lgbm_path = RESULTS_DIR / "lgbm_model.joblib"
    importance_path = RESULTS_DIR / "feature_importance.csv"
    metrics_path = RESULTS_DIR / "validation_metrics.csv"

    for path in (
        glm_path,
        lgbm_path,
        importance_path,
        metrics_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    data = pd.read_parquet(PREPARED_DATA_PATH)

    _, X_val, _, y_val = split_data(data)

    X_reference = X_val.sample(
        n=min(REFERENCE_SIZE, len(X_val)),
        random_state=RANDOM_STATE,
    )

    importance = pd.read_csv(importance_path)

    top_features = (
        importance.loc[
            importance["model"] == "LightGBM"
        ]
        .sort_values("rank")
        .head(N_FEATURES)["feature"]
        .tolist()
    )

    if len(set(top_features)) != N_FEATURES:
        raise ValueError(
            "Expected five unique LightGBM predictors."
        )

    grids = {
        feature: build_partial_dependence_grid(
            X=X_val,
            feature=feature,
            grid_resolution=GRID_RESOLUTION,
        )
        for feature in top_features
    }

    models = {
        "GLM": joblib.load(glm_path),
        "LightGBM": joblib.load(lgbm_path),
    }

    saved_metrics = pd.read_csv(
        metrics_path,
        index_col="model",
    )

    print("Verifying fitted models...")

    for model_name, model in models.items():
        positive_index = list(model.classes_).index(1)

        predictions = model.predict_proba(
            X_val
        )[:, positive_index]

        metrics = evaluate_predictions(
            y_val,
            predictions,
        )

        for metric in ("log_loss", "roc_auc"):
            expected = float(
                saved_metrics.at[model_name, metric]
            )

            if not np.isclose(
                metrics[metric],
                expected,
                atol=1e-10,
                rtol=0,
            ):
                raise ValueError(
                    f"{model_name} {metric} does not match "
                    "the saved validation results."
                )

        print(f"{model_name}: validation metrics verified.")

    print(f"\nValidation observations: {len(X_val):,}")
    print(f"Reference observations: {len(X_reference):,}")
    print(f"Random seed: {RANDOM_STATE}")

    print("\nSelected predictors:")

    for rank, feature in enumerate(top_features, start=1):
        print(
            f"{rank}. {feature}: "
            f"{len(grids[feature])} grid values"
        )

    all_results = []
    total_start = perf_counter()

    for model_name, model in models.items():
        print(f"\nCalculating PDPs for {model_name}...")

        for feature in top_features:
            start_time = perf_counter()

            results = calculate_partial_dependence(
                model=model,
                X=X_reference,
                feature=feature,
                grid_values=grids[feature],
            )

            results.insert(0, "model", model_name)

            all_results.append(results)

            elapsed = perf_counter() - start_time

            print(
                f"{feature}: "
                f"{len(results)} grid values, "
                f"{elapsed:.2f} seconds",
                flush=True,
            )

    combined_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    output_path = RESULTS_DIR / "partial_dependence.csv"

    combined_results.to_csv(
        output_path,
        index=False,
    )

    total_elapsed = perf_counter() - total_start

    print("\nPartial dependence analysis complete.")
    print(f"Total results: {len(combined_results):,}")
    print(f"Elapsed time: {total_elapsed:.2f} seconds")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
