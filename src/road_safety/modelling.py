from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from road_safety.data import PROJECT_ROOT
from road_safety.feature_engineering import (
    build_glm_preprocessor,
    build_lgbm_preprocessor,
)
from road_safety.preprocessing import PREDICTORS, TARGET


RANDOM_STATE = 42
VALIDATION_FRAC = 0.2
N_SPLITS = 5

SCORING = {
    "log_loss": "neg_log_loss",
    "roc_auc": "roc_auc",
}

PRIMARY_METRIC = "log_loss"

GLM_PARAM_GRID = {
    "estimator__C": [0.001, 0.01, 0.1, 1.0],
    "estimator__l1_ratio": [0.0, 0.5, 1.0],
}

LGBM_PARAM_DISTRIBUTIONS = {
    "estimator__learning_rate": [0.01, 0.025, 0.05, 0.1, 0.2],
    "estimator__n_estimators": [100, 200, 400, 600, 800],
    "estimator__num_leaves": [15, 31, 63, 127],
    "estimator__min_child_weight": [0.001, 0.1, 1.0, 10.0, 50.0],
}

LGBM_N_ITER = 50

RESULTS_DIR = PROJECT_ROOT / "results"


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
        max_iter=5000,
        tol=1e-4,
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_glm_preprocessor()),
            ("estimator", estimator),
        ]
    )


def build_lgbm_model(
    learning_rate: float = 0.1,
    n_estimators: int = 100,
    num_leaves: int = 31,
    min_child_weight: float = 0.001,
) -> Pipeline:
    """Construct a LightGBM classification pipeline.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Shrinkage applied to each boosting iteration.
    n_estimators : int, default=100
        Number of boosting iterations.
    num_leaves : int, default=31
        Maximum number of leaves per tree.
    min_child_weight : float, default=0.001
        Minimum sum of Hessians required in a child node.

    Returns
    -------
    Pipeline
        Unfitted pipeline containing feature engineering
        and a LightGBM classifier.
    """
    estimator = LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        min_child_weight=min_child_weight,
        random_state=RANDOM_STATE,
        n_jobs=4,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )

    return Pipeline(
        steps=[
            ("preprocessor", build_lgbm_preprocessor()),
            ("estimator", estimator),
        ]
    )


def build_cv_splitter(
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> StratifiedKFold:
    """Construct a reproducible stratified cross-validation splitter.

    Parameters
    ----------
    n_splits : int, default=5
        Number of cross-validation folds.
    random_state : int, default=42
        Random seed used when shuffling observations.

    Returns
    -------
    StratifiedKFold
        Stratified cross-validation splitter.
    """
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def evaluate_baseline_cv(
    X: pd.DataFrame,
    y: pd.Series,
) -> pd.DataFrame:
    """Evaluate the benchmark using stratified cross-validation.

    Parameters
    ----------
    X : pd.DataFrame
        Training predictors.
    y : pd.Series
        Binary training target.

    Returns
    -------
    pd.DataFrame
        Evaluation metrics for each cross-validation fold.
    """
    model = build_baseline_model()

    scores = cross_validate(
        estimator=model,
        X=X,
        y=y,
        cv=build_cv_splitter(),
        scoring=SCORING,
        return_train_score=False,
        error_score="raise",
        n_jobs=1,
    )

    results = pd.DataFrame({
        "fold": range(1, N_SPLITS + 1),
        "log_loss": -scores["test_log_loss"],
        "roc_auc": scores["test_roc_auc"],
    })

    results["mean_deviance"] = 2 * results["log_loss"]

    return results


def tune_glm(
    X: pd.DataFrame,
    y: pd.Series,
) -> GridSearchCV:
    """Tune the GLM pipeline using grid search.

    Parameters
    ----------
    X : pd.DataFrame
        Training predictors.
    y : pd.Series
        Binary training target.

    Returns
    -------
    GridSearchCV
        Fitted grid search containing the optimal pipeline
        and cross-validation results.
    """
    search = GridSearchCV(
        estimator=build_glm_model(),
        param_grid=GLM_PARAM_GRID,
        scoring=SCORING,
        refit=PRIMARY_METRIC,
        cv=build_cv_splitter(),
        n_jobs=1,
        verbose=2,
        return_train_score=True,
        error_score="raise",
    )

    search.fit(X, y)

    return search


def tune_lgbm(
    X: pd.DataFrame,
    y: pd.Series,
    n_iter: int = LGBM_N_ITER,
) -> RandomizedSearchCV:
    """Tune the LightGBM pipeline using randomised search.

    Parameters
    ----------
    X : pd.DataFrame
        Training predictors.
    y : pd.Series
        Binary training target.
    n_iter : int, optional
        Number of hyperparameter configurations sampled.

    Returns
    -------
    RandomizedSearchCV
        Fitted randomised search containing the optimal
        pipeline and cross-validation results.
    """
    search = RandomizedSearchCV(
        estimator=build_lgbm_model(),
        param_distributions=LGBM_PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring=SCORING,
        refit=PRIMARY_METRIC,
        cv=build_cv_splitter(),
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=2,
        return_train_score=True,
        error_score="raise",
    )

    search.fit(X, y)

    return search


def save_search_results(
    search: GridSearchCV | RandomizedSearchCV,
    model_name: str,
    output_dir: Path = RESULTS_DIR,
) -> None:
    """Save cross-validation results and the optimal fitted pipeline.

    Parameters
    ----------
    search : GridSearchCV or RandomizedSearchCV
        Fitted hyperparameter search object.
    model_name : str
        Name used to identify the model in output files.
    output_dir : Path, optional
        Directory in which to save the results.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = pd.DataFrame(search.cv_results_)

    results["mean_cv_log_loss"] = -results["mean_test_log_loss"]
    results["mean_train_log_loss"] = -results["mean_train_log_loss"]
    results["mean_cv_deviance"] = 2 * results["mean_cv_log_loss"]

    results = results.sort_values("rank_test_log_loss")

    results.to_csv(
        output_dir / f"{model_name}_cv_results.csv",
        index=False,
    )

    joblib.dump(
        search.best_estimator_,
        output_dir / f"{model_name}_model.joblib",
    )
