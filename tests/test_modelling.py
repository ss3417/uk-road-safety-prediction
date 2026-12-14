import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from road_safety.modelling import (
    RANDOM_STATE,
    build_baseline_model,
    build_glm_model,
    build_lgbm_model,
    split_data,
)
from road_safety.preprocessing import PREDICTORS, TARGET
from lightgbm import LGBMClassifier


@pytest.fixture
def prepared_data() -> pd.DataFrame:
    """Create a synthetic prepared dataset for testing."""
    data = pd.DataFrame({
        "collision_index": [str(i) for i in range(100)],
        "date": pd.date_range("2025-01-01", periods=100),
        "time": pd.to_timedelta([8] * 100, unit="h"),
        "latitude": [51.5] * 100,
        "longitude": [-0.1] * 100,
        "speed_limit": [30] * 100,
        "first_road_class": [3] * 100,
        "second_road_class": [0] * 100,
        "light_conditions": [1] * 100,
        "urban_or_rural_area": [1] * 100,
        TARGET: [0] * 75 + [1] * 25,
    })

    return data


@pytest.mark.parametrize(
    "validation_frac, expected_train, expected_val",
    [
        (0.2, 80, 20),
        (0.4, 60, 40),
        (0.5, 50, 50),
    ],
)
def test_split_dimensions(
    prepared_data: pd.DataFrame,
    validation_frac: float,
    expected_train: int,
    expected_val: int,
) -> None:
    """Verify that sample dimensions are correct."""
    X_train, X_val, y_train, y_val = split_data(
        prepared_data,
        validation_frac=validation_frac,
    )

    assert X_train.shape == (expected_train, len(PREDICTORS))
    assert X_val.shape == (expected_val, len(PREDICTORS))
    assert len(y_train) == expected_train
    assert len(y_val) == expected_val


def test_stratification(prepared_data: pd.DataFrame) -> None:
    """Verify that class proportions are preserved."""
    _, _, y_train, y_val = split_data(prepared_data)

    original_proportion = prepared_data[TARGET].mean()

    assert y_train.mean() == pytest.approx(original_proportion)
    assert y_val.mean() == pytest.approx(original_proportion)


def test_no_overlap(prepared_data: pd.DataFrame) -> None:
    """Verify that training and validation samples do not overlap."""
    X_train, X_val, _, _ = split_data(prepared_data)

    assert X_train.index.intersection(X_val.index).empty


def test_index_alignment(prepared_data: pd.DataFrame) -> None:
    """Verify that predictors and targets remain aligned."""
    X_train, X_val, y_train, y_val = split_data(prepared_data)

    assert X_train.index.equals(y_train.index)
    assert X_val.index.equals(y_val.index)


def test_predictor_selection(
    prepared_data: pd.DataFrame,
) -> None:
    """Verify that only the intended predictors are retained."""
    X_train, X_val, _, _ = split_data(prepared_data)

    assert X_train.columns.tolist() == PREDICTORS
    assert X_val.columns.tolist() == PREDICTORS


def test_reproducibility(prepared_data: pd.DataFrame) -> None:
    """Verify that identical seeds produce identical splits."""
    first = split_data(prepared_data, random_state=RANDOM_STATE)
    second = split_data(prepared_data, random_state=RANDOM_STATE)

    for sample_a, sample_b in zip(first, second):
        assert sample_a.equals(sample_b)


@pytest.mark.parametrize(
    "validation_frac",
    [-0.1, 0.0, 1.0, 1.1],
)
def test_invalid_validation_frac(
    prepared_data: pd.DataFrame,
    validation_frac: float,
) -> None:
    """Verify that invalid validation fractions are rejected."""
    with pytest.raises(ValueError, match="validation_frac"):
        split_data(
            prepared_data,
            validation_frac=validation_frac,
        )


def test_input_immutability(
    prepared_data: pd.DataFrame,
) -> None:
    """Verify that splitting does not modify the input."""
    original = prepared_data.copy(deep=True)

    split_data(prepared_data)

    pd.testing.assert_frame_equal(prepared_data, original)


def test_baseline_model_configuration() -> None:
    """Check that the benchmark uses the class prior strategy."""
    model = build_baseline_model()

    assert isinstance(model, DummyClassifier)
    assert model.strategy == "prior"


def test_baseline_predicted_probabilities() -> None:
    """Check that the benchmark predicts training class proportions."""
    X = pd.DataFrame({"feature": [10, 20, 30, 40]})
    y = pd.Series([0, 0, 0, 1])

    model = build_baseline_model()
    model.fit(X, y)

    probabilities = model.predict_proba(X)
    expected = np.tile([0.75, 0.25], (4, 1))

    assert probabilities.shape == (4, 2)

    np.testing.assert_allclose(probabilities, expected)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_glm_model_structure() -> None:
    """Check the structure of the GLM estimator pipeline."""
    model = build_glm_model()

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["preprocessor", "estimator"]
    assert isinstance(model.named_steps["preprocessor"], Pipeline)
    assert isinstance(
        model.named_steps["estimator"], LogisticRegression
    )


@pytest.mark.parametrize(
    "C, l1_ratio",
    [
        (0.01, 0.0),
        (1.0, 0.5),
        (10.0, 1.0),
    ],
)
def test_glm_model_hyperparameters(
    C: float,
    l1_ratio: float,
) -> None:
    """Check that GLM hyperparameters are configured correctly."""
    model = build_glm_model(C=C, l1_ratio=l1_ratio)
    params = model.get_params()

    assert params["estimator__C"] == C
    assert params["estimator__l1_ratio"] == l1_ratio
    assert params["estimator__solver"] == "saga"
    assert params["estimator__random_state"] == RANDOM_STATE
    assert params["estimator__max_iter"] == 1000
    assert params["estimator__tol"] == 1e-4


def test_glm_model_predictions(
    prepared_data: pd.DataFrame,
) -> None:
    """Check that the GLM produces valid class probabilities."""
    X_train, X_val, y_train, _ = split_data(prepared_data)

    model = build_glm_model()
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)

    assert probabilities.shape == (len(X_val), 2)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
    )


def test_glm_model_clone() -> None:
    """Check that the GLM pipeline supports estimator cloning."""
    model = build_glm_model(C=0.1, l1_ratio=0.5)
    cloned_model = clone(model)

    assert cloned_model is not model
    assert cloned_model.get_params()["estimator__C"] == 0.1
    assert cloned_model.get_params()["estimator__l1_ratio"] == 0.5

    assert (
        cloned_model.named_steps["estimator"]
        is not model.named_steps["estimator"]
    )


def test_lgbm_model_structure() -> None:
    """Check the structure of the LightGBM estimator pipeline."""
    model = build_lgbm_model()

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["preprocessor", "estimator"]
    assert isinstance(model.named_steps["preprocessor"], Pipeline)
    assert isinstance(
        model.named_steps["estimator"], LGBMClassifier
    )


@pytest.mark.parametrize(
    "learning_rate, n_estimators, num_leaves, min_child_weight",
    [
        (0.01, 300, 15, 0.001),
        (0.1, 100, 31, 1.0),
        (0.2, 50, 63, 10.0),
    ],
)
def test_lgbm_model_hyperparameters(
    learning_rate: float,
    n_estimators: int,
    num_leaves: int,
    min_child_weight: float,
) -> None:
    """Check that LightGBM hyperparameters are configured correctly."""
    model = build_lgbm_model(
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        min_child_weight=min_child_weight,
    )

    params = model.get_params()

    assert params["estimator__learning_rate"] == learning_rate
    assert params["estimator__n_estimators"] == n_estimators
    assert params["estimator__num_leaves"] == num_leaves
    assert params["estimator__min_child_weight"] == min_child_weight
    assert params["estimator__objective"] == "binary"
    assert params["estimator__boosting_type"] == "gbdt"
    assert params["estimator__random_state"] == RANDOM_STATE
    assert params["estimator__n_jobs"] == 4
    assert params["estimator__verbosity"] == -1
    assert params["estimator__deterministic"] is True
    assert params["estimator__force_col_wise"] is True


def test_lgbm_model_predictions(
    prepared_data: pd.DataFrame,
) -> None:
    """Check that LightGBM produces valid class probabilities."""
    X_train, X_val, y_train, _ = split_data(prepared_data)

    model = build_lgbm_model()
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)

    assert probabilities.shape == (len(X_val), 2)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
    )


def test_lgbm_model_clone() -> None:
    """Check that the LightGBM pipeline supports estimator cloning."""
    model = build_lgbm_model(
        learning_rate=0.05,
        n_estimators=200,
        num_leaves=63,
        min_child_weight=1.0,
    )

    cloned_model = clone(model)

    assert cloned_model is not model

    params = cloned_model.get_params()

    assert params["estimator__learning_rate"] == 0.05
    assert params["estimator__n_estimators"] == 200
    assert params["estimator__num_leaves"] == 63
    assert params["estimator__min_child_weight"] == 1.0

    assert (
        cloned_model.named_steps["estimator"]
        is not model.named_steps["estimator"]
    )
