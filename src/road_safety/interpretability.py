import pandas as pd
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from road_safety.modelling import RANDOM_STATE
from collections.abc import Sequence


def calculate_feature_importance(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 10,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Calculate permutation feature importance for a fitted pipeline.

    Importance is measured as the increase in log loss after
    randomly permuting each original predictor.

    Parameters
    ----------
    model : Pipeline
        Fitted classification pipeline.
    X : pd.DataFrame
        Evaluation predictors before feature engineering.
    y : pd.Series
        Observed binary outcomes.
    n_repeats : int, default=10
        Number of permutation repetitions per predictor.
    random_state : int, default=RANDOM_STATE
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Predictor names, mean permutation importance and
        standard deviation, sorted by decreasing importance.

    Raises
    ------
    ValueError
        If inputs are empty, indices are misaligned,
        predictor names are duplicated or n_repeats is invalid.
    """
    if X.empty or y.empty:
        raise ValueError("Evaluation data must not be empty.")

    if len(X) != len(y):
        raise ValueError("X and y must have equal lengths.")

    if not X.index.equals(y.index):
        raise ValueError("X and y indices must be aligned.")

    if not X.columns.is_unique:
        raise ValueError("Predictor names must be unique.")

    if not isinstance(n_repeats, int) or n_repeats < 1:
        raise ValueError("n_repeats must be a positive integer.")

    importance = permutation_importance(
        estimator=model,
        X=X,
        y=y,
        scoring="neg_log_loss",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )

    results = pd.DataFrame(
        {
            "feature": X.columns,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    )

    return results.sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)


def calculate_partial_dependence(
    model: Pipeline,
    X: pd.DataFrame,
    feature: str,
    grid_values: Sequence,
) -> pd.DataFrame:
    """Calculate partial dependence for an original predictor.

    For each grid value, replace the selected predictor
    across all reference observations and calculate the
    mean predicted probability of the positive class.

    Parameters
    ----------
    model : Pipeline
        Fitted binary classification pipeline.
    X : pd.DataFrame
        Reference observations containing original predictors.
    feature : str
        Predictor for which partial dependence is calculated.
    grid_values : Sequence
        Predictor values at which predictions are evaluated.

    Returns
    -------
    pd.DataFrame
        Predictor name, grid value and mean predicted
        probability for each grid value.

    Raises
    ------
    ValueError
        If reference observations or grid values are empty,
        predictor names are duplicated, the predictor is
        absent, grid values are missing or duplicated, or
        the model does not contain the positive class.
    """
    if X.empty:
        raise ValueError(
            "Reference observations must not be empty."
        )

    if not X.columns.is_unique:
        raise ValueError("Predictor names must be unique.")

    if feature not in X.columns:
        raise ValueError(f"Unknown predictor: {feature}.")

    values = pd.Series(list(grid_values))

    if values.empty:
        raise ValueError("Grid values must not be empty.")

    if values.isna().any():
        raise ValueError("Grid values must not be missing.")

    if not values.is_unique:
        raise ValueError("Grid values must be unique.")

    classes = list(model.classes_)

    if len(classes) != 2 or 1 not in classes:
        raise ValueError(
            "Model must be binary with positive class 1."
        )

    positive_class_index = classes.index(1)

    modified_X = X.copy(deep=True)
    mean_predictions = []

    for value in values:
        modified_X[feature] = pd.Series(
            value,
            index=X.index,
            dtype=X[feature].dtype,
        )

        probabilities = model.predict_proba(
            modified_X
        )[:, positive_class_index]

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Predicted probabilities must be finite."
            )

        if np.any(
            (probabilities < 0) | (probabilities > 1)
        ):
            raise ValueError(
                "Predicted probabilities must be between 0 and 1."
            )

        mean_predictions.append(
            float(np.mean(probabilities))
        )

    return pd.DataFrame(
        {
            "feature": feature,
            "value": values,
            "mean_prediction": mean_predictions,
        }
    )


def build_partial_dependence_grid(
    X: pd.DataFrame,
    feature: str,
    grid_resolution: int = 50,
) -> list:
    """Construct a partial dependence grid for a predictor.

    Continuous geographical predictors use equally spaced
    values between their fifth and ninety-fifth percentiles.
    Dates use weekly observed values. Discrete predictors
    use all observed unique values.

    Parameters
    ----------
    X : pd.DataFrame
        Reference dataset containing original predictors.
    feature : str
        Predictor for which the grid is constructed.
    grid_resolution : int, default=50
        Number of evaluation points for continuous
        geographical predictors.

    Returns
    -------
    list
        Ordered, unique predictor values.

    Raises
    ------
    ValueError
        If the dataset is empty, the predictor is absent
        or unsupported, predictor values are missing,
        or the grid resolution is invalid.
    """
    if X.empty:
        raise ValueError("Reference data must not be empty.")

    if not X.columns.is_unique:
        raise ValueError("Predictor names must be unique.")

    if feature not in X.columns:
        raise ValueError(f"Unknown predictor: {feature}.")

    if (
        not isinstance(grid_resolution, int)
        or grid_resolution < 2
    ):
        raise ValueError(
            "Grid resolution must be an integer of at least 2."
        )

    values = X[feature]

    if values.isna().any():
        raise ValueError(
            f"Predictor {feature} contains missing values."
        )

    if feature in {"latitude", "longitude"}:
        lower = float(values.quantile(0.05))
        upper = float(values.quantile(0.95))

        if not np.isfinite([lower, upper]).all():
            raise ValueError(
                "Geographical grid bounds must be finite."
            )

        grid = np.linspace(
            lower,
            upper,
            num=grid_resolution,
        )

        return np.unique(grid).tolist()

    if feature == "date":
        if not pd.api.types.is_datetime64_any_dtype(values):
            raise ValueError(
                "Date predictor must have a datetime dtype."
            )

        dates = values.drop_duplicates().sort_values()

        return dates.iloc[::7].tolist()

    if feature in {"speed_limit", "second_road_class"}:
        return values.drop_duplicates().sort_values().tolist()

    raise ValueError(
        f"Unsupported partial dependence predictor: {feature}."
    )
