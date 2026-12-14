from time import perf_counter

import pandas as pd

from road_safety.modelling import (
    build_glm_model,
    build_lgbm_model,
    split_data,
)
from road_safety.preprocessing import PREPARED_DATA_PATH


def main() -> None:
    """Execute the model training workflow."""
    data = pd.read_parquet(PREPARED_DATA_PATH)

    print(f"Dataset dimensions: {data.shape}")

    # Create stratified training and validation samples.
    X_train, X_val, y_train, y_val = split_data(data)

    # Inspect sample dimensions.
    print(f"X_train: {X_train.shape}")
    print(f"X_val: {X_val.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_val: {y_val.shape}")

    # Compare target distributions.
    print("\nTraining class proportions:")
    print(y_train.value_counts(normalize=True))

    print("\nValidation class proportions:")
    print(y_val.value_counts(normalize=True))

    # Verify that the samples do not overlap.
    assert X_train.index.intersection(X_val.index).empty

    # Verify that predictors and targets remain aligned.
    assert X_train.index.equals(y_train.index)
    assert X_val.index.equals(y_val.index)

    # Verify that all observations are retained.
    assert len(X_train) + len(X_val) == len(data)

    print("\nSample split validation passed.")

    print("\nTraining initial GLM...")

    glm_model = build_glm_model(
        C=1.0,
        l1_ratio=0.5,
    )

    start_time = perf_counter()
    glm_model.fit(X_train, y_train)
    elapsed_time = perf_counter() - start_time

    print(f"GLM training time: {elapsed_time:.2f} seconds")

    glm_estimator = glm_model.named_steps["estimator"]

    print(f"Iterations: {glm_estimator.n_iter_}")
    print(f"Maximum iterations: {glm_estimator.max_iter}")
    print(f"Coefficient dimensions: {glm_estimator.coef_.shape}")
    print(f"Intercept: {glm_estimator.intercept_}")

    print("\nTraining initial LightGBM...")

    lgbm_model = build_lgbm_model(
        learning_rate=0.1,
        n_estimators=100,
        num_leaves=31,
        min_child_weight=0.001,
    )

    start_time = perf_counter()
    lgbm_model.fit(X_train, y_train)
    elapsed_time = perf_counter() - start_time

    print(f"LightGBM training time: {elapsed_time:.2f} seconds")

    lgbm_estimator = lgbm_model.named_steps["estimator"]

    print(f"Boosting iterations: {lgbm_estimator.n_estimators_}")
    print(f"Number of features: {lgbm_estimator.n_features_in_}")
    print(f"Number of trees: {lgbm_estimator.booster_.num_trees()}")
    print(f"Feature names: {lgbm_estimator.feature_name_}")


if __name__ == "__main__":
    main()
