from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from road_safety.plotting import plot_calibration  # noqa: E402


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
