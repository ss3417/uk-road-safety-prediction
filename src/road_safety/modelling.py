import pandas as pd
from sklearn.model_selection import train_test_split

from road_safety.preprocessing import PREDICTORS, TARGET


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
