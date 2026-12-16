from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.container import BarContainer  # noqa: E402

from road_safety.plotting import (  # noqa: E402
    plot_calibration,
    plot_feature_importance,
    plot_partial_dependence,
    plot_severity_by_speed_and_area,
    plot_severity_by_unknown_count,
    plot_hyperparameter_search,
)


@pytest.fixture
def calibration_results() -> dict[str, pd.DataFrame]:
    """Create synthetic calibration tables for testing."""
    return {
        "GLM": pd.DataFrame(
            {
                "mean_predicted": [0.2, 0.4, 0.6],
                "mean_actual": [0.18, 0.42, 0.58],
                "count": [100, 100, 100],
            }
        ),
        "LightGBM": pd.DataFrame(
            {
                "mean_predicted": [0.1, 0.4, 0.7],
                "mean_actual": [0.12, 0.39, 0.69],
                "count": [100, 100, 100],
            }
        ),
        "Benchmark": pd.DataFrame(
            {
                "mean_predicted": [0.4],
                "mean_actual": [0.4],
                "count": [300],
            }
        ),
    }


def test_plot_calibration_objects(
    calibration_results: dict[str, pd.DataFrame],
) -> None:
    """Check that the function returns figure and axes objects."""
    fig, ax = plot_calibration(calibration_results)

    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert ax.figure is fig
    finally:
        plt.close(fig)


def test_plot_calibration_lines(
    calibration_results: dict[str, pd.DataFrame],
) -> None:
    """Check that all models and the reference line are plotted."""
    fig, ax = plot_calibration(calibration_results)

    try:
        lines = ax.get_lines()
        labels = {line.get_label() for line in lines}

        assert len(lines) == 4
        assert labels == {
            "GLM",
            "LightGBM",
            "Benchmark",
            "Perfect calibration",
        }
    finally:
        plt.close(fig)


def test_plot_calibration_values(
    calibration_results: dict[str, pd.DataFrame],
) -> None:
    """Check that plotted values match the calibration tables."""
    fig, ax = plot_calibration(calibration_results)

    try:
        lines = {
            line.get_label(): line
            for line in ax.get_lines()
        }

        for name, calibration in calibration_results.items():
            ordered = calibration.sort_values("mean_predicted")

            np.testing.assert_allclose(
                lines[name].get_xdata(),
                ordered["mean_predicted"],
            )
            np.testing.assert_allclose(
                lines[name].get_ydata(),
                ordered["mean_actual"],
            )

        reference = lines["Perfect calibration"]

        np.testing.assert_allclose(
            reference.get_xdata(), [0, 1]
        )
        np.testing.assert_allclose(
            reference.get_ydata(), [0, 1]
        )
    finally:
        plt.close(fig)


def test_plot_calibration_axis_limits(
    calibration_results: dict[str, pd.DataFrame],
) -> None:
    """Check that both axes cover the probability range."""
    fig, ax = plot_calibration(calibration_results)

    try:
        assert ax.get_xlim() == pytest.approx((0, 1))
        assert ax.get_ylim() == pytest.approx((0, 1))
    finally:
        plt.close(fig)


def test_plot_calibration_save(
    calibration_results: dict[str, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Check that the figure is saved successfully."""
    output_path = tmp_path / "figures" / "calibration.png"

    fig, _ = plot_calibration(
        calibration_results,
        output_path=output_path,
    )

    try:
        assert output_path.is_file()
        assert output_path.stat().st_size > 0
    finally:
        plt.close(fig)


def test_plot_calibration_empty_results() -> None:
    """Reject an empty dictionary of calibration results."""
    with pytest.raises(
        ValueError,
        match="Calibration results must not be empty.",
    ):
        plot_calibration({})


def test_plot_calibration_empty_table() -> None:
    """Reject an empty calibration table."""
    with pytest.raises(
        ValueError,
        match="Calibration table for GLM is empty.",
    ):
        plot_calibration({"GLM": pd.DataFrame()})


@pytest.mark.parametrize(
    "missing_column",
    ["mean_predicted", "mean_actual", "count"],
)
def test_plot_calibration_missing_columns(
    calibration_results: dict[str, pd.DataFrame],
    missing_column: str,
) -> None:
    """Reject calibration tables missing required columns."""
    invalid = calibration_results["GLM"].drop(
        columns=missing_column
    )

    with pytest.raises(
        ValueError,
        match="Missing calibration columns for GLM.",
    ):
        plot_calibration({"GLM": invalid})


def test_plot_calibration_immutability(
    calibration_results: dict[str, pd.DataFrame],
) -> None:
    """Check that plotting does not modify calibration tables."""
    originals = {
        name: table.copy(deep=True)
        for name, table in calibration_results.items()
    }

    fig, _ = plot_calibration(calibration_results)

    try:
        for name, table in calibration_results.items():
            pd.testing.assert_frame_equal(
                table, originals[name]
            )
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "axis_limits",
    [
        (0.0, 1.0),
        (0.10, 0.45),
        (0.20, 0.80),
    ],
)
def test_plot_calibration_custom_axis_limits(
    calibration_results,
    axis_limits,
):
    """Check that both axes use the specified probability limits."""
    fig, ax = plot_calibration(
        calibration_results,
        axis_limits=axis_limits,
    )

    try:
        assert ax.get_xlim() == pytest.approx(axis_limits)
        assert ax.get_ylim() == pytest.approx(axis_limits)
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "axis_limits",
    [
        (-0.1, 1.0),
        (0.0, 1.1),
        (0.5, 0.5),
        (0.8, 0.2),
    ],
)
def test_plot_calibration_invalid_axis_limits(
    calibration_results,
    axis_limits,
):
    """Reject invalid probability axis limits."""
    with pytest.raises(ValueError, match="Axis limits"):
        plot_calibration(
            calibration_results,
            axis_limits=axis_limits,
        )


def test_plot_calibration_model_markers(calibration_results):
    """Check that models have distinguishable markers."""
    fig, ax = plot_calibration(calibration_results)

    try:
        lines = {
            line.get_label(): line
            for line in ax.get_lines()
        }

        assert lines["Benchmark"].get_marker() == "D"
        assert lines["GLM"].get_marker() == "o"
        assert lines["LightGBM"].get_marker() == "s"

        assert (
            lines["Benchmark"].get_zorder()
            > lines["GLM"].get_zorder()
        )
    finally:
        plt.close(fig)


@pytest.fixture
def importance_results():
    """Create feature importance tables with different rankings."""
    return {
        "GLM": pd.DataFrame(
            {
                "feature": [
                    "speed_limit",
                    "latitude",
                    "longitude",
                ],
                "importance_mean": [0.006, 0.004, 0.002],
                "importance_std": [0.001, 0.0002, 0.0001],
            }
        ),
        "LightGBM": pd.DataFrame(
            {
                "feature": [
                    "latitude",
                    "longitude",
                    "speed_limit",
                ],
                "importance_mean": [0.016, 0.007, 0.003],
                "importance_std": [0.0005, 0.0003, 0.0002],
            }
        ),
    }


def test_plot_feature_importance_returns_objects(
    importance_results,
):
    """Check that the function returns a figure and axes."""
    fig, ax = plot_feature_importance(importance_results)

    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "reference_model, expected_labels",
    [
        (
            "LightGBM",
            ["Latitude", "Longitude", "Speed limit"],
        ),
        (
            "GLM",
            ["Speed limit", "Latitude", "Longitude"],
        ),
    ],
)
def test_plot_feature_importance_ordering(
    importance_results,
    reference_model,
    expected_labels,
):
    """Check that the reference model determines predictor order."""
    fig, ax = plot_feature_importance(
        importance_results,
        reference_model=reference_model,
    )

    try:
        labels = [
            label.get_text()
            for label in ax.get_yticklabels()
        ]

        assert labels == expected_labels
        assert ax.yaxis_inverted()
    finally:
        plt.close(fig)


def test_plot_feature_importance_alignment(
    importance_results,
):
    """Check that importance values align with predictor labels."""
    fig, ax = plot_feature_importance(importance_results)

    try:
        widths = [
            bar.get_width()
            for bar in ax.patches
        ]

        np.testing.assert_allclose(
            widths,
            [
                0.004,
                0.002,
                0.006,
                0.016,
                0.007,
                0.003,
            ],
        )
    finally:
        plt.close(fig)


def test_plot_feature_importance_error_bars(
    importance_results,
):
    """Check that uncertainty bars are included for both models."""
    fig, ax = plot_feature_importance(importance_results)

    try:
        bar_containers = [
            container
            for container in ax.containers
            if isinstance(container, BarContainer)
        ]

        assert len(bar_containers) == 2

        for container in bar_containers:
            assert container.errorbar is not None
            assert container.errorbar.has_xerr
    finally:
        plt.close(fig)


def test_plot_feature_importance_legend(
    importance_results,
):
    """Check that both models appear in the legend."""
    fig, ax = plot_feature_importance(importance_results)

    try:
        _, labels = ax.get_legend_handles_labels()

        assert set(labels) == {"GLM", "LightGBM"}
    finally:
        plt.close(fig)


def test_plot_feature_importance_save(
    importance_results,
    tmp_path,
):
    """Check that the figure is saved to the requested location."""
    output_path = (
        tmp_path / "figures" / "feature_importance.png"
    )

    fig, _ = plot_feature_importance(
        importance_results,
        output_path=output_path,
    )

    try:
        assert output_path.is_file()
        assert output_path.stat().st_size > 0
    finally:
        plt.close(fig)


def test_plot_feature_importance_empty_results():
    """Reject an empty results dictionary."""
    with pytest.raises(ValueError, match="must not be empty"):
        plot_feature_importance({})


def test_plot_feature_importance_missing_reference(
    importance_results,
):
    """Reject an unavailable reference model."""
    with pytest.raises(ValueError, match="Reference model"):
        plot_feature_importance(
            importance_results,
            reference_model="Unknown",
        )


def test_plot_feature_importance_empty_table(
    importance_results,
):
    """Reject an empty model importance table."""
    importance_results["GLM"] = (
        importance_results["GLM"].iloc[:0]
    )

    with pytest.raises(ValueError, match="is empty"):
        plot_feature_importance(importance_results)


@pytest.mark.parametrize(
    "column",
    [
        "feature",
        "importance_mean",
        "importance_std",
    ],
)
def test_plot_feature_importance_missing_columns(
    importance_results,
    column,
):
    """Reject tables missing required columns."""
    importance_results["GLM"] = (
        importance_results["GLM"].drop(columns=column)
    )

    with pytest.raises(ValueError, match="Missing importance"):
        plot_feature_importance(importance_results)


def test_plot_feature_importance_duplicate_predictors(
    importance_results,
):
    """Reject duplicated predictor names."""
    importance_results["GLM"].loc[1, "feature"] = (
        "speed_limit"
    )

    with pytest.raises(ValueError, match="Duplicate predictors"):
        plot_feature_importance(importance_results)


def test_plot_feature_importance_predictor_mismatch(
    importance_results,
):
    """Reject models containing different predictors."""
    importance_results["GLM"].loc[0, "feature"] = "time"

    with pytest.raises(ValueError, match="Predictor mismatch"):
        plot_feature_importance(importance_results)


@pytest.mark.parametrize(
    "column",
    ["importance_mean", "importance_std"],
)
@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_plot_feature_importance_non_finite(
    importance_results,
    column,
    value,
):
    """Reject non-finite importance statistics."""
    importance_results["GLM"].loc[0, column] = value

    with pytest.raises(ValueError, match="Non-finite"):
        plot_feature_importance(importance_results)


def test_plot_feature_importance_negative_std(
    importance_results,
):
    """Reject negative standard deviations."""
    importance_results["GLM"].loc[0, "importance_std"] = -0.01

    with pytest.raises(ValueError, match="Negative importance"):
        plot_feature_importance(importance_results)


def test_plot_feature_importance_negative_mean(
    importance_results,
):
    """Check that negative importance values are preserved."""
    importance_results["GLM"].loc[0, "importance_mean"] = -0.002

    fig, ax = plot_feature_importance(importance_results)

    try:
        widths = [
            bar.get_width()
            for bar in ax.patches
        ]

        assert any(width < 0 for width in widths)
        assert ax.get_xlim()[0] < 0
    finally:
        plt.close(fig)


def test_plot_feature_importance_immutability(
    importance_results,
):
    """Check that plotting does not modify importance tables."""
    originals = {
        name: table.copy(deep=True)
        for name, table in importance_results.items()
    }

    fig, _ = plot_feature_importance(importance_results)

    try:
        for name, table in importance_results.items():
            pd.testing.assert_frame_equal(
                table,
                originals[name],
            )
    finally:
        plt.close(fig)


@pytest.fixture
def pdp_results():
    """Create representative partial dependence results."""
    grids = {
        "latitude": ["51.0", "52.0", "53.0"],
        "longitude": ["-3.0", "-2.0", "-1.0"],
        "date": [
            "2021-01-01",
            "2022-01-01",
            "2023-01-01",
        ],
        "speed_limit": ["20", "30", "60"],
        "second_road_class": ["-1", "0", "1"],
    }

    rows = []

    for feature, values in grids.items():
        for model, predictions in [
            ("GLM", [0.20, 0.23, 0.26]),
            ("LightGBM", [0.21, 0.25, 0.29]),
        ]:
            for value, prediction in zip(
                values,
                predictions,
            ):
                rows.append(
                    {
                        "model": model,
                        "feature": feature,
                        "value": value,
                        "mean_prediction": prediction,
                    }
                )

    return pd.DataFrame(rows)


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
def test_partial_dependence_figure(
    pdp_results,
    feature,
):
    """Check figure creation for every supported predictor."""
    fig, ax = plot_partial_dependence(
        pdp_results,
        feature,
    )

    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

        assert ax.get_xlabel()
        assert ax.get_ylabel()
        assert ax.get_title()

        _, labels = ax.get_legend_handles_labels()

        assert labels == ["GLM", "LightGBM"]

    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "feature",
    ["latitude", "longitude", "speed_limit"],
)
def test_partial_dependence_line_values(
    pdp_results,
    feature,
):
    """Check that line plots display the correct values."""
    fig, ax = plot_partial_dependence(
        pdp_results,
        feature,
    )

    try:
        assert len(ax.lines) == 2

        for line, model in zip(
            ax.lines,
            ["GLM", "LightGBM"],
        ):
            expected = pdp_results.loc[
                (pdp_results["feature"] == feature)
                & (pdp_results["model"] == model)
            ]

            expected_x = pd.to_numeric(
                expected["value"]
            ).to_numpy()

            expected_y = expected[
                "mean_prediction"
            ].to_numpy()

            np.testing.assert_allclose(
                line.get_xdata(),
                expected_x,
            )

            np.testing.assert_allclose(
                line.get_ydata(),
                expected_y,
            )

    finally:
        plt.close(fig)


def test_partial_dependence_date_plot(pdp_results):
    """Check temporal profiles use the correct step style."""
    fig, ax = plot_partial_dependence(
        pdp_results,
        "date",
    )

    try:
        assert len(ax.lines) == 2

        for line in ax.lines:
            assert line.get_drawstyle() == "steps-post"

        expected_dates = pd.to_datetime(
            [
                "2021-01-01",
                "2022-01-01",
                "2023-01-01",
            ]
        )

        for line, expected_y in zip(
            ax.lines,
            [
                [0.20, 0.23, 0.26],
                [0.21, 0.25, 0.29],
            ],
        ):
            actual_dates = pd.to_datetime(
                line.get_xdata()
            )

            np.testing.assert_array_equal(
                actual_dates.to_numpy(),
                expected_dates.to_numpy(),
            )

            np.testing.assert_allclose(
                line.get_ydata(),
                expected_y,
            )

    finally:
        plt.close(fig)


def test_partial_dependence_categorical_bars(
    pdp_results,
):
    """Check categorical labels and grouped bar heights."""
    fig, ax = plot_partial_dependence(
        pdp_results,
        "second_road_class",
    )

    try:
        assert len(ax.containers) == 2
        assert len(ax.patches) == 6

        expected_predictions = [
            [0.20, 0.23, 0.26],
            [0.21, 0.25, 0.29],
        ]

        for container, expected in zip(
            ax.containers,
            expected_predictions,
        ):
            heights = [
                bar.get_height()
                for bar in container
            ]

            np.testing.assert_allclose(
                heights,
                expected,
            )

        labels = [
            tick.get_text()
            for tick in ax.get_xticklabels()
        ]

        assert labels == [
            "Missing",
            "Not at junction",
            "Motorway",
        ]

    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "feature, expected",
    [
        ("latitude", (0.15, 0.35)),
        ("longitude", (0.15, 0.35)),
        ("date", (0.15, 0.35)),
        ("speed_limit", (0.15, 0.35)),
        ("second_road_class", (0.0, 0.35)),
    ],
)
def test_partial_dependence_axis_limits(
    pdp_results,
    feature,
    expected,
):
    """Check consistent and appropriate probability scales."""
    fig, ax = plot_partial_dependence(
        pdp_results,
        feature,
    )

    try:
        assert ax.get_ylim() == pytest.approx(expected)

    finally:
        plt.close(fig)


def test_partial_dependence_save(
    pdp_results,
    tmp_path,
):
    """Check that the figure is saved successfully."""
    output_path = (
        tmp_path
        / "figures"
        / "partial_dependence.png"
    )

    fig, _ = plot_partial_dependence(
        pdp_results,
        "latitude",
        output_path=output_path,
    )

    try:
        assert output_path.is_file()
        assert output_path.stat().st_size > 0

    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "column",
    [
        "model",
        "feature",
        "value",
        "mean_prediction",
    ],
)
def test_partial_dependence_missing_column(
    pdp_results,
    column,
):
    """Reject incomplete partial dependence tables."""
    results = pdp_results.drop(columns=column)

    with pytest.raises(ValueError, match="Missing required"):
        plot_partial_dependence(
            results,
            "latitude",
        )


def test_partial_dependence_empty_results(pdp_results):
    """Reject empty results."""
    with pytest.raises(ValueError, match="must not be empty"):
        plot_partial_dependence(
            pdp_results.iloc[:0],
            "latitude",
        )


def test_partial_dependence_unsupported_feature(
    pdp_results,
):
    """Reject unsupported predictors."""
    with pytest.raises(ValueError, match="Unsupported"):
        plot_partial_dependence(
            pdp_results,
            "unknown",
        )


def test_partial_dependence_absent_feature(pdp_results):
    """Reject supported predictors without results."""
    results = pdp_results.loc[
        pdp_results["feature"] != "latitude"
    ]

    with pytest.raises(ValueError, match="No partial dependence"):
        plot_partial_dependence(
            results,
            "latitude",
        )


def test_partial_dependence_missing_model(pdp_results):
    """Require results for both fitted models."""
    results = pdp_results.loc[
        pdp_results["model"] == "GLM"
    ]

    with pytest.raises(ValueError, match="GLM and LightGBM"):
        plot_partial_dependence(
            results,
            "latitude",
        )


@pytest.mark.parametrize(
    "value, message",
    [
        (np.nan, "missing values"),
        (np.inf, "must be finite"),
        (-np.inf, "must be finite"),
        (-0.1, "between zero and one"),
        (1.1, "between zero and one"),
    ],
)
def test_partial_dependence_invalid_probability(
    pdp_results,
    value,
    message,
):
    """Reject invalid predicted probabilities."""
    pdp_results.loc[0, "mean_prediction"] = value

    with pytest.raises(ValueError, match=message):
        plot_partial_dependence(
            pdp_results,
            "latitude",
        )


def test_partial_dependence_duplicate_grid(pdp_results):
    """Reject repeated grid values within a model."""
    results = pd.concat(
        [
            pdp_results,
            pdp_results.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate grid"):
        plot_partial_dependence(
            results,
            "latitude",
        )


def test_partial_dependence_mismatched_grids(
    pdp_results,
):
    """Require identical evaluation grids across models."""
    results = pdp_results.drop(index=0)

    with pytest.raises(ValueError, match="identical grid"):
        plot_partial_dependence(
            results,
            "latitude",
        )


@pytest.mark.parametrize(
    "limits",
    [
        (-0.1, 0.35),
        (0.15, 1.1),
        (0.35, 0.15),
        (0.25, 0.25),
    ],
)
def test_partial_dependence_invalid_limits(
    pdp_results,
    limits,
):
    """Reject invalid probability axis limits."""
    with pytest.raises(ValueError, match="Axis limits"):
        plot_partial_dependence(
            pdp_results,
            "latitude",
            axis_limits=limits,
        )


def test_partial_dependence_clipped_predictions(
    pdp_results,
):
    """Prevent axis limits from hiding predictions."""
    with pytest.raises(ValueError, match="exclude predictions"):
        plot_partial_dependence(
            pdp_results,
            "latitude",
            axis_limits=(0.22, 0.28),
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
def test_partial_dependence_plot_immutability(
    pdp_results,
    feature,
):
    """Check that plotting preserves the original results."""
    original = pdp_results.copy(deep=True)

    fig, _ = plot_partial_dependence(
        pdp_results,
        feature,
    )

    try:
        pd.testing.assert_frame_equal(
            pdp_results,
            original,
        )

    finally:
        plt.close(fig)

# Again the following tests correspond to the
# additional function written in plotting for the
# report


def test_plot_severity_by_speed_and_area_values():
    df = pd.DataFrame({
        "speed_limit": [20, 20, 20, 20, 30, 30, 30, 30],
        "urban_or_rural_area": [1, 1, 2, 2, 1, 1, 2, 2],
        "serious_or_fatal": [0, 0, 1, 0, 1, 0, 1, 1],
    })

    fig, ax = plot_severity_by_speed_and_area(df)

    try:
        urban = [bar.get_height() for bar in ax.containers[0]]
        rural = [bar.get_height() for bar in ax.containers[1]]

        assert urban == pytest.approx([0, 50])
        assert rural == pytest.approx([50, 100])
    finally:
        plt.close(fig)


def test_plot_severity_by_speed_and_area_excludes_unknown():
    df = pd.DataFrame({
        "speed_limit": [20, 20, 20],
        "urban_or_rural_area": [1, 2, 3],
        "serious_or_fatal": [0, 1, 1],
    })

    fig, ax = plot_severity_by_speed_and_area(df)

    try:
        assert len(ax.containers) == 2
        assert len(ax.patches) == 2
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "df, error_message",
    [
        (
            pd.DataFrame({"speed_limit": [20]}),
            "Required columns are missing",
        ),
        (
            pd.DataFrame(columns=[
                "speed_limit",
                "urban_or_rural_area",
                "serious_or_fatal",
            ]),
            "Input data must not be empty",
        ),
        (
            pd.DataFrame({
                "speed_limit": [20],
                "urban_or_rural_area": [1],
                "serious_or_fatal": [2],
            }),
            "Collision severity must be binary",
        ),
        (
            pd.DataFrame({
                "speed_limit": [20],
                "urban_or_rural_area": [3],
                "serious_or_fatal": [1],
            }),
            "No urban or rural observations found",
        ),
    ],
)
def test_plot_severity_by_speed_and_area_invalid(
    df, error_message
):
    with pytest.raises(ValueError, match=error_message):
        plot_severity_by_speed_and_area(df)


def test_plot_severity_by_speed_and_area_save(tmp_path):
    df = pd.DataFrame({
        "speed_limit": [20, 20],
        "urban_or_rural_area": [1, 2],
        "serious_or_fatal": [0, 1],
    })

    output_path = tmp_path / "severity_speed_area.png"

    fig, _ = plot_severity_by_speed_and_area(
        df, output_path=output_path
    )

    try:
        assert output_path.is_file()
        assert output_path.stat().st_size > 0
    finally:
        plt.close(fig)


def test_plot_severity_by_unknown_count_values():
    df = pd.DataFrame({
        "road_type": [1, 1, 9, 1, 9, 9],
        "weather_conditions": [1, 1, 1, 9, 9, 9],
        "serious_or_fatal": [1, 1, 1, 0, 0, 0],
    })

    unknown_categories = {
        "road_type": 9,
        "weather_conditions": 9,
    }

    fig, ax = plot_severity_by_unknown_count(
        df, unknown_categories
    )

    try:
        heights = [bar.get_height() for bar in ax.patches]

        assert heights == pytest.approx([100, 50, 0])
        assert list(ax.get_xticks()) == [0, 1, 2]
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "df, unknown_categories, error_message",
    [
        (
            pd.DataFrame({
                "serious_or_fatal": [1],
            }),
            {},
            "Unknown categories must not be empty",
        ),
        (
            pd.DataFrame({
                "serious_or_fatal": [1],
            }),
            {"road_type": 9},
            "Required columns are missing",
        ),
        (
            pd.DataFrame(columns=[
                "road_type",
                "serious_or_fatal",
            ]),
            {"road_type": 9},
            "Input data must not be empty",
        ),
        (
            pd.DataFrame({
                "road_type": [9],
                "serious_or_fatal": [2],
            }),
            {"road_type": 9},
            "Collision severity must be binary",
        ),
    ],
)
def test_plot_severity_by_unknown_count_invalid(
    df, unknown_categories, error_message
):
    with pytest.raises(ValueError, match=error_message):
        plot_severity_by_unknown_count(
            df, unknown_categories
        )


def test_plot_severity_by_unknown_count_no_mutation():
    df = pd.DataFrame({
        "road_type": [1, 9],
        "serious_or_fatal": [1, 0],
    })

    original = df.copy(deep=True)

    fig, _ = plot_severity_by_unknown_count(
        df, {"road_type": 9}
    )

    try:
        pd.testing.assert_frame_equal(df, original)
    finally:
        plt.close(fig)


def test_plot_severity_by_unknown_count_save(tmp_path):
    df = pd.DataFrame({
        "road_type": [1, 9],
        "serious_or_fatal": [1, 0],
    })

    output_path = tmp_path / "severity_unknown_count.png"

    fig, _ = plot_severity_by_unknown_count(
        df,
        {"road_type": 9},
        output_path=output_path,
    )

    try:
        assert output_path.is_file()
        assert output_path.stat().st_size > 0
    finally:
        plt.close(fig)


@pytest.fixture
def hyperparameter_results() -> pd.DataFrame:
    """Construct illustrative hyperparameter search results."""
    return pd.DataFrame({
        "mean_train_log_loss": [0.40, 0.52, 0.54],
        "mean_cv_log_loss": [0.55, 0.53, 0.54],
    })


def test_plot_hyperparameter_search_values(
    hyperparameter_results,
):
    """Check that all evaluated configurations are plotted."""
    fig, ax = plot_hyperparameter_search(
        hyperparameter_results,
        benchmark_log_loss=0.553,
    )

    expected = hyperparameter_results[
        ["mean_train_log_loss", "mean_cv_log_loss"]
    ].to_numpy()

    np.testing.assert_allclose(
        ax.collections[0].get_offsets(),
        expected,
    )

    plt.close(fig)


def test_plot_hyperparameter_search_best(
    hyperparameter_results,
):
    """Check that selection is based on CV rather than training loss."""
    fig, ax = plot_hyperparameter_search(
        hyperparameter_results,
        benchmark_log_loss=0.553,
    )

    np.testing.assert_allclose(
        ax.collections[1].get_offsets(),
        [[0.52, 0.53]],
    )

    plt.close(fig)


def test_plot_hyperparameter_search_reference_lines(
    hyperparameter_results,
):
    """Check benchmark and equality reference lines."""
    fig, ax = plot_hyperparameter_search(
        hyperparameter_results,
        benchmark_log_loss=0.553,
    )

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        [0.553, 0.553],
    )

    np.testing.assert_allclose(
        ax.lines[1].get_xdata(),
        ax.lines[1].get_ydata(),
    )

    plt.close(fig)


@pytest.mark.parametrize(
    "column",
    ["mean_train_log_loss", "mean_cv_log_loss"],
)
def test_plot_hyperparameter_search_missing_columns(
    hyperparameter_results,
    column,
):
    """Reject results with missing required columns."""
    results = hyperparameter_results.drop(columns=[column])

    with pytest.raises(ValueError, match="Missing required columns"):
        plot_hyperparameter_search(results, 0.553)


def test_plot_hyperparameter_search_empty(
    hyperparameter_results,
):
    """Reject empty search results."""
    results = hyperparameter_results.iloc[:0]

    with pytest.raises(ValueError, match="must not be empty"):
        plot_hyperparameter_search(results, 0.553)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf, -0.1],
)
@pytest.mark.parametrize(
    "column",
    ["mean_train_log_loss", "mean_cv_log_loss"],
)
def test_plot_hyperparameter_search_invalid_loss(
    hyperparameter_results,
    invalid_value,
    column,
):
    """Reject non-finite or negative loss values."""
    hyperparameter_results.loc[0, column] = invalid_value

    with pytest.raises(ValueError, match="Log loss values"):
        plot_hyperparameter_search(
            hyperparameter_results,
            0.553,
        )


@pytest.mark.parametrize(
    "benchmark",
    [np.nan, np.inf, -np.inf, -0.1],
)
def test_plot_hyperparameter_search_invalid_benchmark(
    hyperparameter_results,
    benchmark,
):
    """Reject invalid benchmark loss values."""
    with pytest.raises(ValueError, match="Benchmark log loss"):
        plot_hyperparameter_search(
            hyperparameter_results,
            benchmark,
        )


def test_plot_hyperparameter_search_non_mutation(
    hyperparameter_results,
):
    """Check that the original results remain unchanged."""
    original = hyperparameter_results.copy(deep=True)

    fig, _ = plot_hyperparameter_search(
        hyperparameter_results,
        0.553,
    )

    pd.testing.assert_frame_equal(
        hyperparameter_results,
        original,
    )

    plt.close(fig)


def test_plot_hyperparameter_search_save(
    hyperparameter_results,
    tmp_path,
):
    """Check that the figure is saved successfully."""
    output_path = tmp_path / "hyperparameter_search.png"

    fig, _ = plot_hyperparameter_search(
        hyperparameter_results,
        benchmark_log_loss=0.553,
        output_path=output_path,
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    plt.close(fig)
