import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from road_safety.interpretability import (
    calculate_feature_importance,
    calculate_partial_dependence,
    build_partial_dependence_grid,
)

from unittest.mock import Mock


@pytest.fixture
def synthetic_data():
    """Create data with one informative and one noise predictor."""
    rng = np.random.default_rng(42)

    signal = rng.normal(size=500)
    noise = rng.normal(size=500)

    X = pd.DataFrame(
        {
            "signal": signal,
            "noise": noise,
        }
    )

    y = pd.Series(
        (signal > 0).astype(int),
        index=X.index,
    )

    return X, y


@pytest.fixture
def fitted_model(synthetic_data):
    """Fit a logistic regression pipeline on synthetic data."""
    X, y = synthetic_data

    model = Pipeline(
        steps=[
            ("estimator", LogisticRegression(random_state=42)),
        ]
    )

    model.fit(X, y)

    return model


def test_feature_importance_structure(
    synthetic_data,
    fitted_model,
):
    """Check the structure and completeness of importance results."""
    X, y = synthetic_data

    results = calculate_feature_importance(
        fitted_model,
        X,
        y,
        n_repeats=5,
    )

    assert isinstance(results, pd.DataFrame)
    assert results.shape == (2, 3)

    assert list(results.columns) == [
        "feature",
        "importance_mean",
        "importance_std",
    ]

    assert set(results["feature"]) == set(X.columns)
    assert results["feature"].is_unique


def test_feature_importance_informative_predictor(
    synthetic_data,
    fitted_model,
):
    """Check that the informative predictor ranks above noise."""
    X, y = synthetic_data

    results = calculate_feature_importance(
        fitted_model,
        X,
        y,
        n_repeats=10,
    )

    importance = results.set_index("feature")

    signal_importance = float(
        importance.at["signal", "importance_mean"]
    )

    noise_importance = float(
        importance.at["noise", "importance_mean"]
    )

    assert signal_importance > noise_importance
    assert signal_importance > 0.0
    assert results.iloc[0]["feature"] == "signal"


def test_feature_importance_finite_values(
    synthetic_data,
    fitted_model,
):
    """Check that importance statistics are numerically valid."""
    X, y = synthetic_data

    results = calculate_feature_importance(
        fitted_model,
        X,
        y,
        n_repeats=5,
    )

    assert np.isfinite(results["importance_mean"]).all()
    assert np.isfinite(results["importance_std"]).all()
    assert (results["importance_std"] >= 0).all()


def test_feature_importance_sorted(
    synthetic_data,
    fitted_model,
):
    """Check that predictors are sorted by decreasing importance."""
    X, y = synthetic_data

    results = calculate_feature_importance(
        fitted_model,
        X,
        y,
        n_repeats=5,
    )

    assert results["importance_mean"].is_monotonic_decreasing


def test_feature_importance_reproducibility(
    synthetic_data,
    fitted_model,
):
    """Check that identical random seeds reproduce results."""
    X, y = synthetic_data

    first = calculate_feature_importance(
        fitted_model,
        X,
        y,
        n_repeats=5,
        random_state=42,
    )

    second = calculate_feature_importance(
        fitted_model,
        X,
        y,
        n_repeats=5,
        random_state=42,
    )

    pd.testing.assert_frame_equal(first, second)


def test_feature_importance_constant_model(synthetic_data):
    """Check that a model ignoring predictors has zero importance."""
    X, y = synthetic_data

    model = Pipeline(
        steps=[
            ("estimator", DummyClassifier(strategy="prior")),
        ]
    )

    model.fit(X, y)

    results = calculate_feature_importance(
        model,
        X,
        y,
        n_repeats=5,
    )

    np.testing.assert_allclose(
        results["importance_mean"],
        0.0,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        results["importance_std"],
        0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("n_repeats", [1, 3, 10])
def test_feature_importance_valid_repeats(
    synthetic_data,
    fitted_model,
    n_repeats,
):
    """Check that valid repetition counts are accepted."""
    X, y = synthetic_data

    results = calculate_feature_importance(
        fitted_model,
        X,
        y,
        n_repeats=n_repeats,
    )

    assert len(results) == X.shape[1]

    if n_repeats == 1:
        np.testing.assert_allclose(
            results["importance_std"],
            0.0,
        )


@pytest.mark.parametrize("n_repeats", [-1, 0, 2.5, "five"])
def test_feature_importance_invalid_repeats(
    synthetic_data,
    fitted_model,
    n_repeats,
):
    """Reject invalid permutation repetition counts."""
    X, y = synthetic_data

    with pytest.raises(ValueError, match="n_repeats"):
        calculate_feature_importance(
            fitted_model,
            X,
            y,
            n_repeats=n_repeats,
        )


@pytest.mark.parametrize("empty_input", ["X", "y", "both"])
def test_feature_importance_empty_inputs(
    synthetic_data,
    fitted_model,
    empty_input,
):
    """Reject empty evaluation data."""
    X, y = synthetic_data

    if empty_input in ("X", "both"):
        X = X.iloc[:0]

    if empty_input in ("y", "both"):
        y = y.iloc[:0]

    with pytest.raises(ValueError, match="must not be empty"):
        calculate_feature_importance(
            fitted_model,
            X,
            y,
        )


def test_feature_importance_unequal_lengths(
    synthetic_data,
    fitted_model,
):
    """Reject predictors and outcomes with unequal lengths."""
    X, y = synthetic_data

    with pytest.raises(ValueError, match="equal lengths"):
        calculate_feature_importance(
            fitted_model,
            X,
            y.iloc[:-1],
        )


def test_feature_importance_misaligned_indices(
    synthetic_data,
    fitted_model,
):
    """Reject incorrectly aligned predictors and outcomes."""
    X, y = synthetic_data

    y = y.iloc[::-1]

    with pytest.raises(ValueError, match="indices must be aligned"):
        calculate_feature_importance(
            fitted_model,
            X,
            y,
        )


def test_feature_importance_duplicate_columns(
    synthetic_data,
    fitted_model,
):
    """Reject duplicate predictor names."""
    X, y = synthetic_data

    X = X.copy()
    X.columns = ["signal", "signal"]

    with pytest.raises(ValueError, match="names must be unique"):
        calculate_feature_importance(
            fitted_model,
            X,
            y,
        )


def test_feature_importance_input_immutability(
    synthetic_data,
    fitted_model,
):
    """Check that permutation does not modify the original data."""
    X, y = synthetic_data

    original_X = X.copy(deep=True)
    original_y = y.copy(deep=True)

    calculate_feature_importance(
        fitted_model,
        X,
        y,
        n_repeats=5,
    )

    pd.testing.assert_frame_equal(X, original_X)
    pd.testing.assert_series_equal(y, original_y)


@pytest.fixture
def partial_dependence_data():
    """Create synthetic data and a fitted binary classifier."""
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        {
            "signal": rng.normal(size=500),
            "negative_signal": rng.normal(size=500),
            "constant": np.ones(500),
        }
    )

    y = (
        X["signal"] - X["negative_signal"] > 0
    ).astype(int)

    model = Pipeline(
        steps=[
            (
                "estimator",
                LogisticRegression(random_state=42),
            ),
        ]
    )

    model.fit(X, y)

    return model, X


def test_partial_dependence_output(
    partial_dependence_data,
):
    """Check the structure and values of the returned table."""
    model, X = partial_dependence_data

    grid = [-2.0, -1.0, 0.0, 1.0, 2.0]

    results = calculate_partial_dependence(
        model=model,
        X=X,
        feature="signal",
        grid_values=grid,
    )

    assert isinstance(results, pd.DataFrame)

    assert list(results.columns) == [
        "feature",
        "value",
        "mean_prediction",
    ]

    assert len(results) == len(grid)
    assert results["feature"].eq("signal").all()
    assert results["value"].tolist() == grid


@pytest.mark.parametrize(
    "value",
    [-2.0, 0.0, 2.0],
)
def test_partial_dependence_correctness(
    partial_dependence_data,
    value,
):
    """Compare partial dependence with manual calculation."""
    model, X = partial_dependence_data

    modified_X = X.copy()
    modified_X["signal"] = value

    expected = model.predict_proba(
        modified_X
    )[:, 1].mean()

    results = calculate_partial_dependence(
        model=model,
        X=X,
        feature="signal",
        grid_values=[value],
    )

    actual = float(results.at[0, "mean_prediction"])

    assert actual == pytest.approx(
        expected,
        abs=1e-12,
        rel=0,
    )


@pytest.mark.parametrize(
    "feature, direction",
    [
        ("signal", 1),
        ("negative_signal", -1),
    ],
)
def test_partial_dependence_monotonicity(
    partial_dependence_data,
    feature,
    direction,
):
    """Check known positive and negative relationships."""
    model, X = partial_dependence_data

    results = calculate_partial_dependence(
        model=model,
        X=X,
        feature=feature,
        grid_values=[-2.0, -1.0, 0.0, 1.0, 2.0],
    )

    differences = np.diff(
        results["mean_prediction"].to_numpy()
    )

    assert np.all(direction * differences > 0)


def test_partial_dependence_probability_bounds(
    partial_dependence_data,
):
    """Check that partial dependence returns valid probabilities."""
    model, X = partial_dependence_data

    results = calculate_partial_dependence(
        model=model,
        X=X,
        feature="signal",
        grid_values=[-10.0, 0.0, 10.0],
    )

    probabilities = results[
        "mean_prediction"
    ].to_numpy()

    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_partial_dependence_reproducibility(
    partial_dependence_data,
):
    """Check that identical inputs produce identical results."""
    model, X = partial_dependence_data

    grid = [-2.0, 0.0, 2.0]

    first = calculate_partial_dependence(
        model, X, "signal", grid
    )

    second = calculate_partial_dependence(
        model, X, "signal", grid
    )

    pd.testing.assert_frame_equal(first, second)


def test_partial_dependence_immutability(
    partial_dependence_data,
):
    """Check that reference observations are not modified."""
    model, X = partial_dependence_data

    original = X.copy(deep=True)

    calculate_partial_dependence(
        model=model,
        X=X,
        feature="signal",
        grid_values=[-2.0, 0.0, 2.0],
    )

    pd.testing.assert_frame_equal(X, original)


@pytest.mark.parametrize(
    "feature, grid",
    [
        (
            "date",
            [
                pd.Timestamp("2022-01-01"),
                pd.Timestamp("2023-01-01"),
            ],
        ),
        ("speed_limit", [20, 30]),
        ("latitude", [51.5, 53.5]),
    ],
)
def test_partial_dependence_preserves_dtype(
    feature,
    grid,
):
    """Check that replacing predictors preserves data types."""
    X = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2021-01-01", "2021-06-01"]
            ),
            "speed_limit": pd.Series(
                [30, 60],
                dtype="int64",
            ),
            "latitude": [51.0, 54.0],
        }
    )

    original_dtypes = X.dtypes.copy()

    model = Mock()
    model.classes_ = np.array([0, 1])

    def predict_proba(data):
        pd.testing.assert_series_equal(
            data.dtypes,
            original_dtypes,
        )

        return np.tile(
            [0.75, 0.25],
            (len(data), 1),
        )

    model.predict_proba.side_effect = predict_proba

    results = calculate_partial_dependence(
        model=model,
        X=X,
        feature=feature,
        grid_values=grid,
    )

    np.testing.assert_allclose(
        results["mean_prediction"],
        [0.25, 0.25],
    )

    assert model.predict_proba.call_count == len(grid)


def test_partial_dependence_empty_data(
    partial_dependence_data,
):
    """Reject empty reference observations."""
    model, X = partial_dependence_data

    with pytest.raises(ValueError, match="must not be empty"):
        calculate_partial_dependence(
            model, X.iloc[:0], "signal", [0.0]
        )


def test_partial_dependence_unknown_feature(
    partial_dependence_data,
):
    """Reject predictors absent from the reference data."""
    model, X = partial_dependence_data

    with pytest.raises(ValueError, match="Unknown predictor"):
        calculate_partial_dependence(
            model, X, "unknown", [0.0]
        )


@pytest.mark.parametrize(
    "grid, message",
    [
        ([], "must not be empty"),
        ([0.0, np.nan], "must not be missing"),
        ([0.0, 0.0], "must be unique"),
    ],
)
def test_partial_dependence_invalid_grid(
    partial_dependence_data,
    grid,
    message,
):
    """Reject empty, missing or duplicated grid values."""
    model, X = partial_dependence_data

    with pytest.raises(ValueError, match=message):
        calculate_partial_dependence(
            model, X, "signal", grid
        )


def test_partial_dependence_duplicate_columns(
    partial_dependence_data,
):
    """Reject duplicated predictor names."""
    model, X = partial_dependence_data

    X = X.rename(
        columns={"negative_signal": "signal"}
    )

    with pytest.raises(ValueError, match="must be unique"):
        calculate_partial_dependence(
            model, X, "signal", [0.0]
        )


@pytest.mark.parametrize(
    "classes, probabilities",
    [
        ([0, 1], [0.7, 0.3]),
        ([1, 0], [0.3, 0.7]),
    ],
)
def test_partial_dependence_positive_class(
    classes,
    probabilities,
):
    """Check that the positive probability column is selected."""
    X = pd.DataFrame({"signal": [0.0, 1.0]})

    model = Mock()
    model.classes_ = np.array(classes)

    model.predict_proba.return_value = np.tile(
        probabilities,
        (len(X), 1),
    )

    results = calculate_partial_dependence(
        model, X, "signal", [0.0]
    )

    assert float(
        results.at[0, "mean_prediction"]
    ) == pytest.approx(0.3)


@pytest.mark.parametrize(
    "classes",
    [
        [0, 2],
        [0, 1, 2],
        [1],
    ],
)
def test_partial_dependence_invalid_classes(
    classes,
):
    """Reject unsupported classification outcomes."""
    X = pd.DataFrame({"signal": [0.0, 1.0]})

    model = Mock()
    model.classes_ = np.array(classes)

    with pytest.raises(ValueError, match="Model must be binary"):
        calculate_partial_dependence(
            model, X, "signal", [0.0]
        )


@pytest.mark.parametrize(
    "probability, message",
    [
        (np.nan, "must be finite"),
        (np.inf, "must be finite"),
        (-np.inf, "must be finite"),
        (-0.1, "must be between 0 and 1"),
        (1.1, "must be between 0 and 1"),
    ],
)
def test_partial_dependence_invalid_predictions(
    probability,
    message,
):
    """Reject invalid predicted probabilities."""
    X = pd.DataFrame({"signal": [0.0, 1.0]})

    model = Mock()
    model.classes_ = np.array([0, 1])

    model.predict_proba.return_value = np.tile(
        [0.5, probability],
        (len(X), 1),
    )

    with pytest.raises(ValueError, match=message):
        calculate_partial_dependence(
            model, X, "signal", [0.0]
        )


@pytest.fixture
def grid_data():
    """Create representative road safety predictors."""
    return pd.DataFrame(
        {
            "latitude": np.linspace(50, 60, 100),
            "longitude": np.linspace(-7, 2, 100),
            "date": pd.date_range(
                "2021-01-01",
                periods=100,
                freq="D",
            ),
            "speed_limit": [20, 30, 40, 60, 70] * 20,
            "second_road_class": [-1, 0, 1, 3, 6] * 20,
        }
    )


@pytest.mark.parametrize(
    "feature",
    ["latitude", "longitude"],
)
@pytest.mark.parametrize(
    "resolution",
    [10, 50, 100],
)
def test_geographical_grid(
    grid_data,
    feature,
    resolution,
):
    """Check geographical grid resolution and spacing."""
    grid = build_partial_dependence_grid(
        X=grid_data,
        feature=feature,
        grid_resolution=resolution,
    )

    assert len(grid) == resolution

    assert grid[0] == pytest.approx(
        grid_data[feature].quantile(0.05)
    )

    assert grid[-1] == pytest.approx(
        grid_data[feature].quantile(0.95)
    )

    differences = np.diff(grid)

    assert np.all(differences > 0)

    np.testing.assert_allclose(
        differences,
        differences[0],
    )


def test_geographical_grid_constant(grid_data):
    """Check that constant predictors produce one grid value."""
    grid_data["latitude"] = 52.0

    grid = build_partial_dependence_grid(
        grid_data,
        "latitude",
    )

    assert grid == [52.0]


def test_date_grid(grid_data):
    """Check that dates are selected at weekly intervals."""
    grid = build_partial_dependence_grid(
        grid_data,
        "date",
    )

    expected = pd.date_range(
        "2021-01-01",
        periods=15,
        freq="7D",
    ).tolist()

    assert grid == expected

    assert all(
        isinstance(value, pd.Timestamp)
        for value in grid
    )


def test_date_grid_unordered_duplicates():
    """Check that dates are sorted and deduplicated."""
    X = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2021-01-03",
                    "2021-01-01",
                    "2021-01-02",
                    "2021-01-01",
                ]
            )
        }
    )

    grid = build_partial_dependence_grid(
        X,
        "date",
    )

    assert grid == [pd.Timestamp("2021-01-01")]


def test_date_grid_invalid_dtype():
    """Reject dates that have not been converted to datetime."""
    X = pd.DataFrame(
        {
            "date": [
                "2021-01-01",
                "2021-01-02",
            ]
        }
    )

    with pytest.raises(ValueError, match="datetime dtype"):
        build_partial_dependence_grid(X, "date")


@pytest.mark.parametrize(
    "feature, expected",
    [
        (
            "speed_limit",
            [20, 30, 40, 60, 70],
        ),
        (
            "second_road_class",
            [-1, 0, 1, 3, 6],
        ),
    ],
)
def test_discrete_grid(
    grid_data,
    feature,
    expected,
):
    """Check that discrete grids contain observed values only."""
    grid = build_partial_dependence_grid(
        grid_data,
        feature,
    )

    assert grid == expected


@pytest.mark.parametrize(
    "resolution",
    [-1, 0, 1, 2.5, "50"],
)
def test_grid_invalid_resolution(
    grid_data,
    resolution,
):
    """Reject invalid geographical grid resolutions."""
    with pytest.raises(ValueError, match="Grid resolution"):
        build_partial_dependence_grid(
            grid_data,
            "latitude",
            grid_resolution=resolution,
        )


@pytest.mark.parametrize(
    "feature",
    [
        "latitude",
        "longitude",
        "date",
        "speed_limit",
        "second_road_class",
    ],
)
def test_grid_missing_values(
    grid_data,
    feature,
):
    """Reject predictors containing missing values."""
    grid_data.loc[0, feature] = None

    with pytest.raises(ValueError, match="missing values"):
        build_partial_dependence_grid(
            grid_data,
            feature,
        )


@pytest.mark.parametrize(
    "value",
    [np.inf, -np.inf],
)
def test_grid_non_finite_bounds(value):
    """Reject non-finite geographical grid bounds."""
    X = pd.DataFrame(
        {"latitude": [value] * 100}
    )

    with np.errstate(invalid="ignore"):
        with pytest.raises(ValueError, match="must be finite"):
            build_partial_dependence_grid(
                X,
                "latitude",
            )


def test_grid_empty_data(grid_data):
    """Reject empty reference datasets."""
    with pytest.raises(ValueError, match="must not be empty"):
        build_partial_dependence_grid(
            grid_data.iloc[:0],
            "latitude",
        )


def test_grid_unknown_feature(grid_data):
    """Reject predictors absent from the dataset."""
    with pytest.raises(ValueError, match="Unknown predictor"):
        build_partial_dependence_grid(
            grid_data,
            "unknown",
        )


def test_grid_unsupported_feature(grid_data):
    """Reject predictors without a supported grid strategy."""
    grid_data["unsupported"] = 1

    with pytest.raises(ValueError, match="Unsupported"):
        build_partial_dependence_grid(
            grid_data,
            "unsupported",
        )


def test_grid_duplicate_columns(grid_data):
    """Reject duplicated predictor names."""
    X = grid_data.rename(
        columns={"longitude": "latitude"}
    )

    with pytest.raises(ValueError, match="must be unique"):
        build_partial_dependence_grid(
            X,
            "latitude",
        )


@pytest.mark.parametrize(
    "feature",
    [
        "latitude",
        "longitude",
        "date",
        "speed_limit",
        "second_road_class",
    ],
)
def test_grid_immutability(
    grid_data,
    feature,
):
    """Check that grid construction preserves reference data."""
    original = grid_data.copy(deep=True)

    build_partial_dependence_grid(
        grid_data,
        feature,
    )

    pd.testing.assert_frame_equal(
        grid_data,
        original,
    )
