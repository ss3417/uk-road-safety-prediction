import numpy as np
import pandas as pd
import pytest

from road_safety.preprocessing import (
    IDENTIFIER,
    PREDICTORS,
    RAW_TARGET,
    TARGET,
    clean_data,
)


@pytest.fixture
def raw_data() -> pd.DataFrame:
    """Create a small, valid collision dataset for testing."""
    return pd.DataFrame({
        "collision_index": ["001", "002", "003"],
        "date": ["01/01/2023", "15/06/2024", "31/12/2025"],
        "time": ["08:30", "14:45", "23:59"],
        "latitude": [51.5, 52.2, 55.9],
        "longitude": [-0.1, 0.1, -3.2],
        "speed_limit": [30, 40, 60],
        "first_road_class": [3, 4, 6],
        "second_road_class": [0, -1, 3],
        "light_conditions": [1, 4, 6],
        "urban_or_rural_area": [1, 1, 2],
        "collision_severity": [1, 2, 3],
        "number_of_vehicles": [2, 1, 3],
    })


def test_output_schema(raw_data: pd.DataFrame) -> None:
    """Check that cleaning returns the expected columns."""
    result = clean_data(raw_data)

    expected_columns = [IDENTIFIER, *PREDICTORS, TARGET]

    assert result.columns.tolist() == expected_columns
    assert result.shape == (3, 11)
    assert RAW_TARGET not in result.columns
    assert "number_of_vehicles" not in result.columns


@pytest.mark.parametrize(
    "severity, expected",
    [
        (1, 1),
        (2, 1),
        (3, 0),
    ],
)
def test_binary_target(
    raw_data: pd.DataFrame,
    severity: int,
    expected: int,
) -> None:
    """Check that severity codes are correctly mapped."""
    raw_data[RAW_TARGET] = severity

    result = clean_data(raw_data)

    assert (result[TARGET] == expected).all()


@pytest.mark.parametrize(
    "column, invalid_value",
    [
        ("speed_limit", -1),
        ("speed_limit", 999),
        ("latitude", np.nan),
        ("longitude", np.nan),
    ],
)
def test_remove_invalid_observations(
    raw_data: pd.DataFrame,
    column: str,
    invalid_value: int | float,
) -> None:
    """Check that invalid observations are removed."""
    raw_data.loc[0, column] = invalid_value

    result = clean_data(raw_data)

    assert len(result) == 2
    assert result[IDENTIFIER].tolist() == ["002", "003"]
    assert result.index.tolist() == [0, 1]


@pytest.mark.parametrize(
    "column, invalid_value, expected_error",
    [
        ("latitude", 100.0, "Coordinates outside"),
        ("longitude", -100.0, "Coordinates outside"),
        (RAW_TARGET, 4, "Invalid collision severity"),
        (RAW_TARGET, -1, "Invalid collision severity"),
        ("first_road_class", 99, "Invalid category codes"),
        ("second_road_class", 99, "Invalid category codes"),
        ("light_conditions", 99, "Invalid category codes"),
        ("urban_or_rural_area", 99, "Invalid category codes"),
    ],
)
def test_invalid_values(
    raw_data: pd.DataFrame,
    column: str,
    invalid_value: int | float,
    expected_error: str,
) -> None:
    """Check that invalid values raise appropriate errors."""
    raw_data.loc[0, column] = invalid_value

    with pytest.raises(ValueError, match=expected_error):
        clean_data(raw_data)


@pytest.mark.parametrize(
    "column",
    [IDENTIFIER, RAW_TARGET, *PREDICTORS],
)
def test_missing_required_columns(
    raw_data: pd.DataFrame,
    column: str,
) -> None:
    """Check that missing required columns raise an error."""
    raw_data = raw_data.drop(columns=[column])

    with pytest.raises(ValueError, match="Missing required columns"):
        clean_data(raw_data)


def test_missing_identifiers(raw_data: pd.DataFrame) -> None:
    """Check that missing identifiers raise an error."""
    raw_data.loc[0, IDENTIFIER] = None

    with pytest.raises(ValueError, match="identifiers contain missing"):
        clean_data(raw_data)


def test_duplicate_identifiers(raw_data: pd.DataFrame) -> None:
    """Check that duplicate identifiers raise an error."""
    raw_data.loc[1, IDENTIFIER] = raw_data.loc[0, IDENTIFIER]

    with pytest.raises(ValueError, match="Duplicate collision identifiers"):
        clean_data(raw_data)


def test_temporal_conversion(raw_data: pd.DataFrame) -> None:
    """Check that dates and times are correctly converted."""
    result = clean_data(raw_data)

    assert pd.api.types.is_datetime64_any_dtype(result["date"])
    assert pd.api.types.is_timedelta64_dtype(result["time"])

    expected_dates = [
        pd.Timestamp("2023-01-01"),
        pd.Timestamp("2024-06-15"),
        pd.Timestamp("2025-12-31"),
    ]

    expected_times = [
        pd.Timedelta(hours=8, minutes=30),
        pd.Timedelta(hours=14, minutes=45),
        pd.Timedelta(hours=23, minutes=59),
    ]

    assert result["date"].tolist() == expected_dates
    assert result["time"].tolist() == expected_times


@pytest.mark.parametrize(
    "column, invalid_value",
    [
        ("date", "31/02/2024"),
        ("date", "invalid"),
        ("date", None),
        ("time", "25:00"),
        ("time", "12:60"),
        ("time", None),
    ],
)
def test_invalid_temporal_values(
    raw_data: pd.DataFrame,
    column: str,
    invalid_value: str | None,
) -> None:
    """Check that invalid or missing temporal values raise errors."""
    raw_data.loc[0, column] = invalid_value

    with pytest.raises(ValueError):
        clean_data(raw_data)


@pytest.mark.parametrize(
    "column, code",
    [
        ("first_road_class", -1),
        ("second_road_class", -1),
        ("second_road_class", 0),
        ("second_road_class", 9),
        ("light_conditions", -1),
        ("light_conditions", 7),
        ("urban_or_rural_area", 3),
    ],
)
def test_preserve_category_codes(
    raw_data: pd.DataFrame,
    column: str,
    code: int,
) -> None:
    """Check that valid categorical codes are preserved."""
    raw_data.loc[0, column] = code

    result = clean_data(raw_data)

    assert len(result) == len(raw_data)
    assert result.loc[0, column] == code
    assert pd.api.types.is_integer_dtype(result[column])


def test_preserve_identifiers(raw_data: pd.DataFrame) -> None:
    """Check that identifiers retain their original values."""
    result = clean_data(raw_data)

    assert result[IDENTIFIER].tolist() == ["001", "002", "003"]
    assert pd.api.types.is_string_dtype(result[IDENTIFIER])
    assert result[IDENTIFIER].is_unique


def test_input_immutability(raw_data: pd.DataFrame) -> None:
    """Check that cleaning does not modify the input data."""
    original = raw_data.copy(deep=True)

    clean_data(raw_data)

    pd.testing.assert_frame_equal(raw_data, original)
