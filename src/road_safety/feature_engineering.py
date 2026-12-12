import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)
from road_safety.preprocessing import VALID_CATEGORY_CODES

GEOGRAPHICAL_FEATURES = [
    "latitude",
    "longitude",
]

GLM_CATEGORICAL_FEATURES = [
    "year",
    "day_of_week",
    "speed_limit",
    "first_road_class",
    "second_road_class",
    "light_conditions",
    "urban_or_rural_area",
    "speed_area",
    "light_area",
    "speed_road_class",
]

LGBM_CATEGORICAL_FEATURES = [
    "day_of_week",
    "first_road_class",
    "second_road_class",
    "light_conditions",
    "urban_or_rural_area",
]


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar and time-of-day features.

    Parameters
    ----------
    df : pd.DataFrame
        Prepared dataset containing date and time columns.

    Returns
    -------
    pd.DataFrame
        Dataset with extracted temporal features replacing
        the original date and time columns.
    """
    result = df.copy()

    # Capture annual trends, seasonality and weekly patterns
    # identified during exploratory data analysis.
    result["year"] = result["date"].dt.year
    result["month"] = result["date"].dt.month
    result["day_of_week"] = result["date"].dt.day_of_week

    # Extract hour of day to capture variation in collision
    # severity across the daily cycle.
    result["hour"] = (
        result["time"].dt.total_seconds() // 3600
    ).astype("int64")

    # Remove the original temporal columns after extraction.
    result = result.drop(columns=["date", "time"])

    return result


def create_interaction_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Create categorical interaction features for the GLM.

    Parameters
    ----------
    df : pd.DataFrame
        Data containing the relevant road characteristics.

    Returns
    -------
    pd.DataFrame
        Copy of the input with additional interaction features.
    """
    result = df.copy()

    # Allow the relationship between speed limit and collision
    # severity to vary between urban and rural environments.
    result["speed_area"] = (
        result["speed_limit"].astype(str)
        + "_"
        + result["urban_or_rural_area"].astype(str)
    )

    # Capture differences in the relationship between lighting
    # and severity across urban and rural environments.
    result["light_area"] = (
        result["light_conditions"].astype(str)
        + "_"
        + result["urban_or_rural_area"].astype(str)
    )

    # Allow the relationship between speed limit and severity
    # to vary across different road classifications.
    result["speed_road_class"] = (
        result["speed_limit"].astype(str)
        + "_"
        + result["first_road_class"].astype(str)
    )

    return result


def encode_lgbm_categories(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Convert categorical predictors to pandas categorical types.

    Parameters
    ----------
    df : pd.DataFrame
        Data containing extracted temporal and road features.

    Returns
    -------
    pd.DataFrame
        Copy of the input with categorical predictors encoded
        using consistent category definitions.
    """
    result = df.copy()

    # Use predefined categories to ensure consistent encoding
    # across training, validation and future predictions.
    category_codes = {
        **VALID_CATEGORY_CODES,
        "day_of_week": set(range(7)),
    }

    for column in LGBM_CATEGORICAL_FEATURES:
        result[column] = pd.Categorical(
            result[column],
            categories=sorted(category_codes[column]),
            ordered=False,
        )

    return result


class CyclicalEncoder(TransformerMixin, BaseEstimator):
    """Encode periodic numerical features using sine and cosine.

    Cyclical encoding preserves the proximity of observations
    at opposite ends of a periodic scale, such as midnight
    and 23:00, or December and January.

    Parameters
    ----------
    period : int
        Number of units in one complete cycle.
    """

    def __init__(self, period: int = 24) -> None:
        self.period = period

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray | None = None,
    ) -> "CyclicalEncoder":
        """Validate input and initialise the transformer."""
        if self.period <= 0:
            raise ValueError("period must be positive.")

        validate_data(self, X, reset=True, dtype="numeric")

        return self

    def transform(
        self,
        X: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        """Transform numerical features into cyclical components."""
        check_is_fitted(self, "n_features_in_")

        values = validate_data(
            self, X, reset=False, dtype="numeric"
        )

        # Map periodic values onto a circle so that the
        # beginning and end of each cycle remain adjacent.
        angles = 2 * np.pi * values / self.period

        return np.column_stack([
            np.sin(angles),
            np.cos(angles),
        ])

    def get_feature_names_out(
        self,
        input_features: list[str] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Return names of the transformed features."""
        check_is_fitted(self, "n_features_in_")

        if input_features is None:
            input_features = getattr(
                self,
                "feature_names_in_",
                [f"x{i}" for i in range(self.n_features_in_)],
            )

        if len(input_features) != self.n_features_in_:
            raise ValueError("Incorrect number of input features.")

        return np.array(
            [f"{name}_sin" for name in input_features]
            + [f"{name}_cos" for name in input_features],
            dtype=object,
        )


def build_glm_preprocessor() -> Pipeline:
    """Construct the feature engineering pipeline for the GLM.

    Returns
    -------
    Pipeline
        Unfitted preprocessing pipeline containing temporal
        extraction, categorical interactions, cyclical encoding,
        geographical transformations and one-hot encoding.
    """
    # Capture nonlinear geographical relationships while
    # ensuring comparable feature scales for regularisation.
    geographical_pipeline = Pipeline(
        steps=[
            ("initial_scaling", StandardScaler()),
            (
                "polynomial",
                PolynomialFeatures(
                    degree=2,
                    include_bias=False,
                ),
            ),
            ("final_scaling", StandardScaler()),
        ]
    )

    # Apply transformations appropriate to each feature group.
    column_transformer = ColumnTransformer(
        transformers=[
            (
                "geographical",
                geographical_pipeline,
                GEOGRAPHICAL_FEATURES,
            ),
            (
                "hour",
                CyclicalEncoder(period=24),
                ["hour"],
            ),
            (
                "month",
                CyclicalEncoder(period=12),
                ["month"],
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
                GLM_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )

    # Encapsulate all feature engineering within the pipeline
    # so fitted transformations are learned within each
    # training fold during cross-validation.
    return Pipeline(
        steps=[
            (
                "temporal",
                FunctionTransformer(
                    create_temporal_features,
                    validate=False,
                ),
            ),
            (
                "interactions",
                FunctionTransformer(
                    create_interaction_features,
                    validate=False,
                ),
            ),
            ("encoding", column_transformer),
        ]
    )


def build_lgbm_preprocessor() -> Pipeline:
    """Construct the feature engineering pipeline for LightGBM.

    Returns
    -------
    Pipeline
        Unfitted preprocessing pipeline containing temporal
        extraction and native categorical encoding.
    """
    # Retain numerical features in their original form because
    # trees can capture nonlinearities and interactions directly.
    return Pipeline(
        steps=[
            (
                "temporal",
                FunctionTransformer(
                    create_temporal_features,
                    validate=False,
                ),
            ),
            (
                "categorical",
                FunctionTransformer(
                    encode_lgbm_categories,
                    validate=False,
                ),
            ),
        ]
    )
