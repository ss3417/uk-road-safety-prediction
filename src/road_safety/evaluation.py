import numpy as np
import pandas as pd
from sklearn.metrics import (
    log_loss,
    mean_squared_error,
    roc_auc_score,
)


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Evaluate binary classification probability predictions.

    Parameters
    ----------
    y_true : pd.Series or np.ndarray
        Observed binary outcomes, encoded as zero or one.
    y_pred : pd.Series or np.ndarray
        Predicted probabilities of the positive class.

    Returns
    -------
    dict[str, float]
        Predictive accuracy, ranking and bias metrics.

    Raises
    ------
    ValueError
        If inputs are invalid or incompatible.
    """
    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred, dtype=float)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(actual) != len(predicted):
        raise ValueError("Inputs must have equal lengths.")

    if len(actual) == 0:
        raise ValueError("Inputs must not be empty.")

    if not np.isin(actual, [0, 1]).all():
        raise ValueError("Outcomes must be binary.")

    if np.unique(actual).size != 2:
        raise ValueError("Both outcome classes must be present.")

    if not np.isfinite(predicted).all():
        raise ValueError("Predictions must be finite.")

    if np.any((predicted < 0) | (predicted > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    if isinstance(y_true, pd.Series) and isinstance(
        y_pred, pd.Series
    ):
        if not y_true.index.equals(y_pred.index):
            raise ValueError("Input indices must be aligned.")

    loss = float(log_loss(actual, predicted))
    auc = float(roc_auc_score(actual, predicted))

    return {
        "log_loss": loss,
        "mean_deviance": 2 * loss,
        "brier_score": float(
            mean_squared_error(actual, predicted)
        ),
        "roc_auc": auc,
        "normalised_gini": 2 * auc - 1,
        "mean_prediction_bias": float(
            np.mean(predicted - actual)
        ),
    }


def calculate_calibration(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    n_bins: int | float = 10,
) -> pd.DataFrame:
    """Calculate observed and predicted probabilities by quantile.

    Parameters
    ----------
    y_true : pd.Series or np.ndarray
        Observed binary outcomes.
    y_pred : pd.Series or np.ndarray
        Predicted probabilities of the positive class.
    n_bins : int or float, default=10
        Maximum number of quantile-based probability groups.
        Must be an integer of at least 2.

    Returns
    -------
    pd.DataFrame
        Mean predicted probability, observed outcome proportion
        and observation count for each probability group.
    """
    if not isinstance(n_bins, int) or n_bins < 2:
        raise ValueError("n_bins must be an integer of at least 2.")

    evaluate_predictions(y_true, y_pred)

    data = pd.DataFrame(
        {
            "actual": np.asarray(y_true),
            "predicted": np.asarray(y_pred, dtype=float),
        }
    )

    if data["predicted"].nunique() == 1:
        data["bin"] = 0
    else:
        data["bin"] = pd.qcut(
            data["predicted"],
            q=n_bins,
            labels=False,
            duplicates="drop",
        )

    if data["bin"].isna().all():
        data["bin"] = 0

    calibration = (
        data.groupby("bin", observed=True)
        .agg(
            mean_predicted=("predicted", "mean"),
            mean_actual=("actual", "mean"),
            count=("actual", "size"),
        )
        .reset_index(drop=True)
    )

    return calibration
