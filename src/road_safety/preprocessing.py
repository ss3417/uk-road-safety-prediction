from pathlib import Path

import pandas as pd

from road_safety.data import PROJECT_ROOT

PREPARED_DATA_PATH = PROJECT_ROOT / "data" / "prepared.parquet"


IDENTIFIER = "collision_index"

RAW_TARGET = "collision_severity"

TARGET = "serious_or_fatal"

PREDICTORS = [
    "date",
    "time",
    "latitude",
    "longitude",
    "speed_limit",
    "first_road_class",
    "second_road_class",
    "light_conditions",
    "urban_or_rural_area",
]

REQUIRED_COLUMNS = [
    IDENTIFIER,
    *PREDICTORS,
    RAW_TARGET,
]

VALID_SPEED_LIMITS = {20, 30, 40, 50, 60, 70}

VALID_SEVERITY_CODES = {1, 2, 3}

VALID_CATEGORY_CODES = {
    "first_road_class": {-1, 1, 2, 3, 4, 5, 6},
    "second_road_class": {-1, 0, 1, 2, 3, 4, 5, 6, 9},
    "light_conditions": {-1, 1, 4, 5, 6, 7},
    "urban_or_rural_area": {-1, 1, 2, 3},
}


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw collision data for binary severity prediction.

    Parameters
    ----------
    df : pd.DataFrame
        Raw collision-level data.

    Returns
    -------
    pd.DataFrame
        Cleaned collision data containing retained predictors,
        a unique collision identifier and a binary target.
    """
    # Validate required columns.
    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Select required columns without modifying the input.
    result = df[REQUIRED_COLUMNS].copy()

    # Validate collision identifiers.
    if result[IDENTIFIER].isna().any():
        raise ValueError("Collision identifiers contain missing values.")

    result[IDENTIFIER] = result[IDENTIFIER].astype("string")

    if result[IDENTIFIER].duplicated().any():
        raise ValueError("Duplicate collision identifiers detected.")

    # Validate the original target.
    if not result[RAW_TARGET].isin(VALID_SEVERITY_CODES).all():
        raise ValueError("Invalid collision severity codes detected.")

    # Remove observations with invalid speed limits or missing coordinates.
    valid_speed = result["speed_limit"].isin(VALID_SPEED_LIMITS)

    valid_coordinates = (
        result["latitude"].notna()
        & result["longitude"].notna()
    )

    result = result.loc[valid_speed & valid_coordinates].copy()

    # Validate geographical boundaries.
    valid_latitude = result["latitude"].between(49, 61)
    valid_longitude = result["longitude"].between(-9, 3)

    if not (valid_latitude & valid_longitude).all():
        raise ValueError("Coordinates outside expected geographical bounds.")

    # Convert dates into datetime values.
    result["date"] = pd.to_datetime(
        result["date"],
        format="%d/%m/%Y",
        errors="raise",
    )

    # Parse times and convert to elapsed time since midnight.
    parsed_time = pd.to_datetime(
        result["time"],
        format="%H:%M",
        errors="raise",
    )

    result["time"] = (
        parsed_time - parsed_time.dt.normalize()
    )

    # Validate temporal completeness.
    if result[["date", "time"]].isna().any().any():
        raise ValueError("Missing date or time values detected.")

    # Validate categorical codes.
    for column, valid_codes in VALID_CATEGORY_CODES.items():
        invalid_mask = ~result[column].isin(valid_codes)

        if invalid_mask.any():
            invalid_values = result.loc[
                invalid_mask, column
            ].unique()

            raise ValueError(
                f"Invalid category codes in {column}: "
                f"{invalid_values}"
            )

        result[column] = result[column].astype("int64")

    # Construct the binary classification target.
    result[TARGET] = result[RAW_TARGET].isin([1, 2]).astype("int64")

    # Remove the original severity variable to prevent target leakage.
    result = result.drop(columns=[RAW_TARGET])

    # Reset the index following observation filtering.
    result = result.reset_index(drop=True)

    return result


def save_prepared_data(
    df: pd.DataFrame,
    output_path: Path = PREPARED_DATA_PATH,
) -> None:
    """Save prepared collision data in Parquet format.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned collision dataset.
    output_path : Path
        Destination of the prepared Parquet file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(
        output_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )
