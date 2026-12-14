import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from road_safety.preprocessing import PREDICTORS, TARGET
from road_safety.feature_engineering import build_glm_preprocessor


RANDOM_STATE = 42
VALIDATION_FRAC = 0.2
N_SPLITS = 5


def split_data(
    df: pd.DataFrame,
    validation_frac: float = VALIDATION_FRAC,
    random_state: int = RANDOM_STATE,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """Create stratified training and validation samples.

    Parameters
    ----------
    df : pd.DataFrame
        Prepared collision dataset.
    validation_frac : float, optional
        Proportion allocated to the validation sample.
    random_state : int, optional
        Random seed used for reproducible splitting.

    Returns
    -------
    tuple
        X_train, X_val, y_train and y_val.
    """
    if not 0 < validation_frac < 1:
        raise ValueError(
            "validation_frac must be between 0 and 1."
        )

    X = df[PREDICTORS]
    y = df[TARGET]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=validation_frac,
        random_state=random_state,
        stratify=y,
    )

    # Stratification preserves target class proportions in both samples.
    return X_train, X_val, y_train, y_val


def build_baseline_model() -> DummyClassifier:
    """Construct a constant-probability benchmark classifier.

    Returns
    -------
    DummyClassifier
        Unfitted classifier that predicts probabilities based on
        the class proportions observed in the training sample.
    """
    return DummyClassifier(strategy="prior")


def build_glm_model(
    C: float = 1.0,
    l1_ratio: float = 0.5,
) -> Pipeline:
    """Construct a regularised logistic regression pipeline.

    Parameters
    ----------
    C : float, default=1.0
        Inverse regularisation strength. Smaller values correspond
        to stronger regularisation.
    l1_ratio : float, default=0.5
        Relative contribution of L1 regularisation.

    Returns
    -------
    Pipeline
        Unfitted pipeline containing feature engineering and
        regularised logistic regression.
    """
    estimator = LogisticRegression(
        solver="saga",
        C=C,
        l1_ratio=l1_ratio,
        max_iter=1000,
        tol=1e-4,
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_glm_preprocessor()),
            ("estimator", estimator),
        ]
    )
