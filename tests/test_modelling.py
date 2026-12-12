import pandas as pd
import pytest

from road_safety.modelling import split_data
from road_safety.preprocessing import PREDICTORS, TARGET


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
    first = split_data(prepared_data, random_state=42)
    second = split_data(prepared_data, random_state=42)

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
