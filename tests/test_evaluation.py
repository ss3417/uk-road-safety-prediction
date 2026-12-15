import numpy as np
import pandas as pd
import pytest

from road_safety.evaluation import (
    evaluate_predictions,
    calculate_calibration,
)


@pytest.mark.parametrize(
    "predictions, expected_loss, expected_brier, expected_auc",
    [
        ([0.0, 1.0], 0.0, 0.0, 1.0),
        ([0.5, 0.5], np.log(2), 0.25, 0.5),
        ([0.2, 0.8], -np.log(0.8), 0.04, 1.0),
        ([0.8, 0.2], -np.log(0.2), 0.64, 0.0),
    ],
)
def test_evaluation_metrics(
    predictions: list[float],
    expected_loss: float,
    expected_brier: float,
    expected_auc: float,
) -> None:
    """Check metrics against known theoretical values."""
    actual = np.array([0, 1])
    predicted = np.array(predictions)

    results = evaluate_predictions(actual, predicted)

    assert results["log_loss"] == pytest.approx(expected_loss)
    assert results["mean_deviance"] == pytest.approx(
        2 * expected_loss
    )
    assert results["brier_score"] == pytest.approx(expected_brier)
    assert results["roc_auc"] == pytest.approx(expected_auc)
    assert results["normalised_gini"] == pytest.approx(
        2 * expected_auc - 1
    )
    assert results["mean_prediction_bias"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "predictions, expected_bias",
    [
        ([0.4, 0.8], 0.1),
        ([0.2, 0.6], -0.1),
        ([0.2, 0.8], 0.0),
    ],
)
def test_prediction_bias(
    predictions: list[float],
    expected_bias: float,
) -> None:
    """Check positive, negative and zero prediction bias."""
    results = evaluate_predictions(
        np.array([0, 1]),
        np.array(predictions),
    )

    assert results["mean_prediction_bias"] == pytest.approx(
        expected_bias
    )


@pytest.mark.parametrize(
    "actual, predicted, error_message",
    [
        (
            [[0, 1]], [0.2, 0.8],
            "Inputs must be one-dimensional.",
        ),
        (
            [0, 1], [[0.2, 0.8]],
            "Inputs must be one-dimensional.",
        ),
        (
            [0, 1], [0.5],
            "Inputs must have equal lengths.",
        ),
        (
            [], [],
            "Inputs must not be empty.",
        ),
        (
            [0, 2], [0.2, 0.8],
            "Outcomes must be binary.",
        ),
        (
            [0, np.nan], [0.2, 0.8],
            "Outcomes must be binary.",
        ),
        (
            [0, 0], [0.2, 0.8],
            "Both outcome classes must be present.",
        ),
        (
            [1, 1], [0.2, 0.8],
            "Both outcome classes must be present.",
        ),
        (
            [0, 1], [np.nan, 0.8],
            "Predictions must be finite.",
        ),
        (
            [0, 1], [0.2, np.inf],
            "Predictions must be finite.",
        ),
        (
            [0, 1], [-0.1, 0.8],
            "Probabilities must be between 0 and 1.",
        ),
        (
            [0, 1], [0.2, 1.1],
            "Probabilities must be between 0 and 1.",
        ),
    ],
)
def test_invalid_inputs(
    actual: list,
    predicted: list,
    error_message: str,
) -> None:
    """Check that invalid evaluation inputs are rejected."""
    with pytest.raises(ValueError, match=error_message):
        evaluate_predictions(
            np.array(actual),
            np.array(predicted),
        )


def test_aligned_series() -> None:
    """Check evaluation with aligned pandas Series."""
    actual = pd.Series([0, 1], index=[10, 20])
    predicted = pd.Series([0.2, 0.8], index=[10, 20])

    results = evaluate_predictions(actual, predicted)

    assert results["roc_auc"] == pytest.approx(1.0)
    assert results["brier_score"] == pytest.approx(0.04)


def test_misaligned_series() -> None:
    """Reject pandas Series with misaligned indices."""
    actual = pd.Series([0, 1], index=[10, 20])
    predicted = pd.Series([0.8, 0.2], index=[20, 10])

    with pytest.raises(
        ValueError,
        match="Input indices must be aligned.",
    ):
        evaluate_predictions(actual, predicted)


def test_input_immutability() -> None:
    """Check that evaluation does not modify its inputs."""
    actual = pd.Series([0, 1])
    predicted = pd.Series([0.2, 0.8])

    actual_original = actual.copy()
    predicted_original = predicted.copy()

    evaluate_predictions(actual, predicted)

    pd.testing.assert_series_equal(actual, actual_original)
    pd.testing.assert_series_equal(predicted, predicted_original)


def test_calibration_values() -> None:
    """Check calibration against known group-level values."""
    actual = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    predicted = np.array(
        [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
    )

    results = calculate_calibration(
        actual, predicted, n_bins=2
    )

    np.testing.assert_allclose(
        results["mean_predicted"], [0.25, 0.75]
    )
    np.testing.assert_allclose(
        results["mean_actual"], [0.25, 0.75]
    )
    np.testing.assert_array_equal(
        results["count"], [4, 4]
    )


@pytest.mark.parametrize("n_bins", [2, 5, 10, 20])
def test_calibration_bin_counts(n_bins: int) -> None:
    """Check the number of bins and conservation of observations."""
    actual = np.tile([0, 1], 50)
    predicted = np.linspace(0.01, 0.99, 100)

    results = calculate_calibration(
        actual, predicted, n_bins=n_bins
    )

    assert len(results) == n_bins
    assert results["count"].sum() == len(actual)
    assert (results["count"] > 0).all()


def test_calibration_constant_predictions() -> None:
    """Check calibration for a constant-probability benchmark."""
    actual = np.array([0, 0, 0, 1])
    predicted = np.full(4, 0.25)

    results = calculate_calibration(actual, predicted)

    assert len(results) == 1
    assert results["mean_predicted"].iloc[0] == pytest.approx(
        0.25
    )
    assert results["mean_actual"].iloc[0] == pytest.approx(
        0.25
    )
    assert results["count"].iloc[0] == 4


def test_calibration_tied_predictions() -> None:
    """Check that repeated probabilities do not lose observations."""
    actual = np.tile([0, 1], 50)
    predicted = np.repeat([0.2, 0.8], 50)

    results = calculate_calibration(
        actual, predicted, n_bins=10
    )

    assert 1 <= len(results) <= 10
    assert results["count"].sum() == len(actual)
    assert (results["count"] > 0).all()


def test_calibration_weighted_means() -> None:
    """Check that grouped means preserve overall sample means."""
    actual = np.tile([0, 1], 50)
    predicted = np.linspace(0.1, 0.8, 100)

    results = calculate_calibration(
        actual, predicted, n_bins=7
    )

    weighted_predicted = np.average(
        results["mean_predicted"],
        weights=results["count"],
    )
    weighted_actual = np.average(
        results["mean_actual"],
        weights=results["count"],
    )

    assert weighted_predicted == pytest.approx(
        predicted.mean()
    )
    assert weighted_actual == pytest.approx(actual.mean())


@pytest.mark.parametrize("n_bins", [-1, 0, 1, 2.5])
def test_calibration_invalid_bins(
    n_bins: int | float,
) -> None:
    """Reject invalid numbers of calibration bins."""
    with pytest.raises(
        ValueError,
        match="n_bins must be an integer of at least 2.",
    ):
        calculate_calibration(
            np.array([0, 1]),
            np.array([0.2, 0.8]),
            n_bins=n_bins,
        )


def test_calibration_input_immutability() -> None:
    """Check that calibration does not modify its inputs."""
    actual = pd.Series([0, 0, 1, 1])
    predicted = pd.Series([0.1, 0.2, 0.7, 0.8])

    actual_original = actual.copy()
    predicted_original = predicted.copy()

    calculate_calibration(actual, predicted, n_bins=2)

    pd.testing.assert_series_equal(actual, actual_original)
    pd.testing.assert_series_equal(predicted, predicted_original)
