import pandas as pd
import numpy as np

from road_safety.preprocessing import PREPARED_DATA_PATH
from road_safety.modelling import split_data
from road_safety.feature_engineering import (
    build_glm_preprocessor,
    build_lgbm_preprocessor,
)
from scipy.sparse import issparse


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

    print("\nValidating GLM preprocessing...")

    glm_preprocessor = build_glm_preprocessor()
    X_train_glm = glm_preprocessor.fit_transform(X_train)

    print(f"GLM training dimensions: {X_train_glm.shape}")
    print(f"Sparse matrix: {issparse(X_train_glm)}")

    assert X_train_glm.shape[0] == len(X_train)
    assert issparse(X_train_glm)
    assert np.isfinite(X_train_glm.data).all()

    density = X_train_glm.nnz / (
        X_train_glm.shape[0] * X_train_glm.shape[1]
    )

    print(f"Matrix density: {density:.2%}")
    print("GLM preprocessing validation passed.")

    print("\nValidating LightGBM preprocessing...")

    lgbm_preprocessor = build_lgbm_preprocessor()
    X_train_lgbm = lgbm_preprocessor.fit_transform(X_train)

    print(f"LightGBM training dimensions: {X_train_lgbm.shape}")

    assert X_train_lgbm.shape[0] == len(X_train)
    assert isinstance(X_train_lgbm, pd.DataFrame)
    assert not X_train_lgbm.isna().any().any()

    print("LightGBM preprocessing validation passed.")


if __name__ == "__main__":
    main()
