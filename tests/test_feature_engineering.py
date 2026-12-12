import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from road_safety.feature_engineering import (
    create_temporal_features,
    CyclicalEncoder,
    create_interaction_features,
    encode_lgbm_categories,
    LGBM_CATEGORICAL_FEATURES,
    build_glm_preprocessor,
    build_lgbm_preprocessor,
)
from road_safety.preprocessing import VALID_CATEGORY_CODES
from scipy.sparse import issparse
from collections.abc import Callable
from sklearn.pipeline import Pipeline


@pytest.fixture
def temporal_data() -> pd.DataFrame:
    """Create synthetic collision data for temporal feature testing."""
    return pd.DataFrame({
        "date": pd.to_datetime([
            "2021-01-01",
            # Includes a leap day as a temporal boundary case.
            "2024-02-29",
            "2025-12-31",
        ]),
        "time": pd.to_timedelta([
            "00:00:00",
            "14:45:00",
            "23:59:00",
        ]),
        "speed_limit": [30, 40, 60],
    })


@pytest.mark.parametrize(
    "column, expected",
    [
        ("year", [2021, 2024, 2025]),
        ("month", [1, 2, 12]),
        ("day_of_week", [4, 3, 2]),
        ("hour", [0, 14, 23]),
    ],
)
def test_temporal_feature_values(
    temporal_data: pd.DataFrame,
    column: str,
    expected: list[int],
) -> None:
    """Verify that temporal features are extracted correctly."""
    result = create_temporal_features(temporal_data)

    assert result[column].tolist() == expected


def test_original_columns_removed(
    temporal_data: pd.DataFrame,
) -> None:
    """Verify that redundant temporal columns are removed."""
    result = create_temporal_features(temporal_data)

    assert "date" not in result.columns
    assert "time" not in result.columns


def test_other_features_preserved(
    temporal_data: pd.DataFrame,
) -> None:
    """Verify that unrelated predictors remain unchanged."""
    result = create_temporal_features(temporal_data)

    pd.testing.assert_series_equal(
        result["speed_limit"],
        temporal_data["speed_limit"],
    )


def test_temporal_dimensions(
    temporal_data: pd.DataFrame,
) -> None:
    """Verify the expected dimensions after transformation."""
    result = create_temporal_features(temporal_data)

    assert result.shape == (3, 5)


def test_index_preservation(
    temporal_data: pd.DataFrame,
) -> None:
    """Verify that observation indices remain unchanged."""
    temporal_data.index = [10, 25, 42]

    result = create_temporal_features(temporal_data)

    assert result.index.equals(temporal_data.index)


def test_temporal_input_immutability(
    temporal_data: pd.DataFrame,
) -> None:
    """Verify that feature extraction does not modify the input."""
    original = temporal_data.copy(deep=True)

    create_temporal_features(temporal_data)

    pd.testing.assert_frame_equal(temporal_data, original)


@pytest.mark.parametrize(
    "period, value, expected_sin, expected_cos",
    [
        (24, 0, 0.0, 1.0),
        (24, 6, 1.0, 0.0),
        (24, 12, 0.0, -1.0),
        (24, 18, -1.0, 0.0),
        (24, 24, 0.0, 1.0),
        (12, 3, 1.0, 0.0),
        (12, 6, 0.0, -1.0),
        (12, 9, -1.0, 0.0),
        (12, 12, 0.0, 1.0),
    ],
)
def test_cyclical_values(
    period: int,
    value: int,
    expected_sin: float,
    expected_cos: float,
) -> None:
    """Verify the mathematical correctness of cyclical encoding."""
    X = np.array([[value]])
    encoder = CyclicalEncoder(period=period)

    result = encoder.fit_transform(X)

    np.testing.assert_allclose(
        result,
        [[expected_sin, expected_cos]],
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "period, first, last",
    [
        (24, 0, 23),
        (12, 1, 12),
    ],
)
def test_cyclical_proximity(
    period: int,
    first: int,
    last: int,
) -> None:
    """Verify that neighbouring cyclical endpoints remain close."""
    X = np.array([[first], [last], [first + 1]])

    encoder = CyclicalEncoder(period=period)
    result = encoder.fit_transform(X)

    boundary_distance = np.linalg.norm(
        result[0] - result[1]
    )

    adjacent_distance = np.linalg.norm(
        result[0] - result[2]
    )

    assert boundary_distance == pytest.approx(adjacent_distance)


@pytest.mark.parametrize("n_features", [1, 2, 3])
def test_cyclical_dimensions(n_features: int) -> None:
    """Verify that each input feature produces two outputs."""
    X = np.ones((5, n_features))

    encoder = CyclicalEncoder()
    result = encoder.fit_transform(X)

    assert result.shape == (5, 2 * n_features)


def test_cyclical_feature_names() -> None:
    """Verify that transformed features have meaningful names."""
    X = pd.DataFrame({"hour": [0, 6, 12]})

    encoder = CyclicalEncoder(period=24)
    encoder.fit(X)

    assert encoder.get_feature_names_out().tolist() == [
        "hour_sin",
        "hour_cos",
    ]


@pytest.mark.parametrize("period", [0, -1, -24])
def test_invalid_period(period: int) -> None:
    """Verify that non-positive periods are rejected."""
    encoder = CyclicalEncoder(period=period)

    with pytest.raises(ValueError, match="period"):
        encoder.fit(np.array([[1]]))


def test_cyclical_not_fitted() -> None:
    """Verify that transformation requires prior fitting."""
    encoder = CyclicalEncoder()

    with pytest.raises(NotFittedError):
        encoder.transform(np.array([[1]]))


def test_cyclical_clone() -> None:
    """Verify compatibility with sklearn estimator cloning."""
    encoder = CyclicalEncoder(period=12)

    cloned_encoder = clone(encoder)

    assert cloned_encoder.period == 12
    assert cloned_encoder is not encoder


def test_cyclical_input_immutability() -> None:
    """Verify that encoding does not modify the input."""
    X = np.array([[0], [6], [12], [18]])
    original = X.copy()

    encoder = CyclicalEncoder()
    encoder.fit_transform(X)

    np.testing.assert_array_equal(X, original)


def test_cyclical_inconsistent_features() -> None:
    """Verify that inconsistent input dimensions are rejected."""
    encoder = CyclicalEncoder()
    encoder.fit(np.array([[1], [2]]))

    with pytest.raises(ValueError):
        encoder.transform(np.array([[1, 2]]))


@pytest.fixture
def interaction_data() -> pd.DataFrame:
    """Provide representative road characteristics."""
    return pd.DataFrame(
        {
            "speed_limit": [30, 60, 70, 20],
            "urban_or_rural_area": [1, 2, 2, 1],
            "light_conditions": [1, 6, 4, -1],
            "first_road_class": [3, 4, 1, -1],
        }
    )


@pytest.mark.parametrize(
    "column, expected",
    [
        ("speed_area", ["30_1", "60_2", "70_2", "20_1"]),
        ("light_area", ["1_1", "6_2", "4_2", "-1_1"]),
        ("speed_road_class", ["30_3", "60_4", "70_1", "20_-1"]),
    ],
)
def test_interaction_values(
    interaction_data: pd.DataFrame,
    column: str,
    expected: list[str],
) -> None:
    """Verify that categorical interactions are correctly constructed."""
    result = create_interaction_features(interaction_data)

    assert result[column].tolist() == expected


def test_interaction_main_effects(
    interaction_data: pd.DataFrame,
) -> None:
    """Verify that original predictors remain unchanged."""
    result = create_interaction_features(interaction_data)

    pd.testing.assert_frame_equal(
        result[interaction_data.columns],
        interaction_data,
    )


def test_interaction_dimensions(
    interaction_data: pd.DataFrame,
) -> None:
    """Verify that exactly three features are added."""
    result = create_interaction_features(interaction_data)

    assert result.shape == (
        len(interaction_data),
        interaction_data.shape[1] + 3,
    )


def test_interaction_immutability(
    interaction_data: pd.DataFrame,
) -> None:
    """Verify that feature engineering does not modify the input."""
    original = interaction_data.copy(deep=True)

    create_interaction_features(interaction_data)

    pd.testing.assert_frame_equal(
        interaction_data,
        original,
    )


def test_interaction_index(
    interaction_data: pd.DataFrame,
) -> None:
    """Verify that observation indices are preserved."""
    interaction_data.index = [10, 25, 42, 100]

    result = create_interaction_features(interaction_data)

    pd.testing.assert_index_equal(
        result.index,
        interaction_data.index,
    )


@pytest.fixture
def lgbm_data() -> pd.DataFrame:
    """Create sample data following temporal feature extraction."""
    return pd.DataFrame(
        {
            "year": [2021, 2022, 2024, 2025],
            "month": [1, 6, 9, 12],
            "day_of_week": [0, 2, 5, 6],
            "hour": [8, 14, 18, 23],
            "latitude": [51.5, 52.2, 53.4, 55.9],
            "longitude": [-0.1, 0.1, -2.2, -3.2],
            "speed_limit": [30, 40, 60, 70],
            "first_road_class": [3, 4, 6, -1],
            "second_road_class": [0, -1, 3, 9],
            "light_conditions": [1, 4, 6, -1],
            "urban_or_rural_area": [1, 1, 2, 2],
        }
    )


@pytest.mark.parametrize("column", LGBM_CATEGORICAL_FEATURES)
def test_encode_lgbm_categories_dtype(
    lgbm_data: pd.DataFrame,
    column: str,
) -> None:
    """Check that categorical predictors have categorical dtypes."""
    result = encode_lgbm_categories(lgbm_data)

    assert isinstance(result[column].dtype, pd.CategoricalDtype)


@pytest.fixture
def pipeline_data() -> pd.DataFrame:
    """Create sample data before feature engineering."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2021-01-01", "2022-06-15", "2024-09-21", "2025-12-31"]
            ),
            "time": pd.to_timedelta(
                ["08:30:00", "14:45:00", "18:00:00", "23:59:00"]
            ),
            "latitude": [51.5, 52.2, 53.4, 55.9],
            "longitude": [-0.1, 0.1, -2.2, -3.2],
            "speed_limit": [30, 40, 60, 70],
            "first_road_class": [3, 4, 6, -1],
            "second_road_class": [0, -1, 3, 9],
            "light_conditions": [1, 4, 6, -1],
            "urban_or_rural_area": [1, 1, 2, 2],
        }
    )


def test_glm_preprocessor_row_count(
    pipeline_data: pd.DataFrame,
) -> None:
    """Check that preprocessing preserves the number of observations."""
    pipeline = build_glm_preprocessor()
    result = pipeline.fit_transform(pipeline_data)

    assert result.shape[0] == len(pipeline_data)


def test_glm_preprocessor_output(
    pipeline_data: pd.DataFrame,
) -> None:
    """Check that GLM preprocessing produces valid sparse output."""
    pipeline = build_glm_preprocessor()
    result = pipeline.fit_transform(pipeline_data)

    assert issparse(result)
    assert np.isfinite(result.data).all()


def test_glm_preprocessor_unseen_categories(
    pipeline_data: pd.DataFrame,
) -> None:
    """Check that unseen categories can be transformed."""
    train = pipeline_data.iloc[:3]
    validation = pipeline_data.iloc[3:]

    pipeline = build_glm_preprocessor()

    train_result = pipeline.fit_transform(train)
    validation_result = pipeline.transform(validation)

    assert validation_result.shape[0] == len(validation)
    assert train_result.shape[1] == validation_result.shape[1]
    assert np.isfinite(validation_result.data).all()


def test_lgbm_preprocessor_output(
    pipeline_data: pd.DataFrame,
) -> None:
    """Check the output structure of LightGBM preprocessing."""
    pipeline = build_lgbm_preprocessor()
    result = pipeline.fit_transform(pipeline_data)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (len(pipeline_data), 11)
    assert result.index.equals(pipeline_data.index)
    assert not result.isna().any().any()


@pytest.mark.parametrize("column", LGBM_CATEGORICAL_FEATURES)
def test_lgbm_preprocessor_categorical_dtypes(
    pipeline_data: pd.DataFrame,
    column: str,
) -> None:
    """Check categorical dtypes after complete preprocessing."""
    pipeline = build_lgbm_preprocessor()
    result = pipeline.fit_transform(pipeline_data)

    assert isinstance(result[column].dtype, pd.CategoricalDtype)


@pytest.mark.parametrize(
    "builder",
    [build_glm_preprocessor, build_lgbm_preprocessor],
)
def test_preprocessor_input_immutability(
    pipeline_data: pd.DataFrame,
    builder: Callable[[], Pipeline],
) -> None:
    """Check that preprocessing does not modify the input data."""
    original = pipeline_data.copy(deep=True)

    pipeline = builder()
    pipeline.fit_transform(pipeline_data)

    pd.testing.assert_frame_equal(pipeline_data, original)


@pytest.mark.parametrize("column", LGBM_CATEGORICAL_FEATURES)
def test_lgbm_category_value_preservation(
    lgbm_data: pd.DataFrame,
    column: str,
) -> None:
    """Check that categorical encoding preserves original values."""
    result = encode_lgbm_categories(lgbm_data)

    pd.testing.assert_series_equal(
        result[column].astype("int64"),
        lgbm_data[column].astype("int64"),
    )

    assert not result[column].isna().any()


@pytest.mark.parametrize("column", LGBM_CATEGORICAL_FEATURES)
def test_lgbm_category_definitions(
    lgbm_data: pd.DataFrame,
    column: str,
) -> None:
    """Check that categorical definitions are fixed and unordered."""
    result = encode_lgbm_categories(lgbm_data)

    expected = (
        list(range(7))
        if column == "day_of_week"
        else sorted(VALID_CATEGORY_CODES[column])
    )

    assert result[column].cat.categories.tolist() == expected
    assert not result[column].cat.ordered
