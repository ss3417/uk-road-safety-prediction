from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from typing import Optional, Union, Tuple
from os import PathLike


def plot_target_distribution(
    df: pd.DataFrame,
    target: str,
) -> tuple[Figure, Axes]:
    """Plot the frequency distribution of a binary target."""
    counts = df[target].value_counts().sort_index()
    proportions = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["Slight", "Serious or fatal"],
        counts.reindex([0, 1], fill_value=0),
        color=["steelblue", "indianred"],
    )

    labels = [
        f"{count:,}\n({percentage:.2f}%)"
        for count, percentage in zip(
            counts.reindex([0, 1], fill_value=0),
            proportions.reindex([0, 1], fill_value=0),
        )
    ]

    ax.bar_label(bars, labels=labels, padding=5)

    ax.set(
        title="Distribution of road collision severity",
        xlabel="Collision severity",
        ylabel="Number of collisions",
    )

    ax.set_ylim(0, counts.max() * 1.15)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()

    return fig, ax


def plot_severity_rate(
    df: pd.DataFrame,
    feature: str,
    target: str,
    xlabel: str,
    title: str,
    plot_type: str = "bar",
) -> tuple[Figure, Axes]:
    """Plot the conditional severity rate by feature value."""
    rates = df.groupby(feature)[target].mean() * 100
    baseline = df[target].mean() * 100

    fig, ax = plt.subplots(figsize=(10, 5))

    if plot_type == "bar":
        ax.bar(
            range(len(rates)),
            rates.values,
            color="steelblue",
        )

    elif plot_type == "line":
        ax.plot(
            rates.index,
            rates.values,
            marker="o",
            color="steelblue",
        )

    else:
        raise ValueError("plot_type must be 'bar' or 'line'.")

    ax.axhline(
        baseline,
        color="indianred",
        linestyle="--",
        label=f"Overall severity rate ({baseline:.2f}%)",
    )

    ax.set(
        title=title,
        xlabel=xlabel,
        ylabel="Serious or fatal collisions (%)",
    )

    if plot_type == "bar":
        ax.set_xticks(
            range(len(rates)),
            labels=rates.index.astype(str),
        )
    else:
        ax.set_xticks(rates.index)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()

    return fig, ax


def plot_collision_locations(
    df: pd.DataFrame,
    sample_size: int = 20_000,
    random_state: int = 42,
) -> tuple[Figure, Axes]:
    """Plot a random sample of collision locations by severity."""
    sample = df.sample(
        n=min(sample_size, len(df)),
        random_state=random_state,
    )

    fig, ax = plt.subplots(figsize=(8, 10))

    for severity, label, colour in [
        (0, "Slight", "steelblue"),
        (1, "Serious or fatal", "indianred"),
    ]:
        subset = sample.loc[
            sample["serious_or_fatal"].eq(severity)
        ]

        ax.scatter(
            subset["longitude"],
            subset["latitude"],
            s=3,
            alpha=0.3,
            color=colour,
            label=label,
        )

    ax.set(
        title="Geographical distribution of road collisions",
        xlabel="Longitude (degrees)",
        ylabel="Latitude (degrees)",
    )

    ax.set_aspect(1.7)
    ax.legend()
    fig.tight_layout()

    return fig, ax


def plot_spatial_severity(
    df: pd.DataFrame,
    gridsize: int = 50,
    min_count: int = 100,
) -> tuple[Figure, Axes]:
    """Plot conditional collision severity rates across spatial cells."""
    fig, ax = plt.subplots(figsize=(8, 10))

    hexbin = ax.hexbin(
        df["longitude"],
        df["latitude"],
        C=df["serious_or_fatal"] * 100,
        reduce_C_function=np.mean,
        gridsize=gridsize,
        mincnt=min_count,
        cmap="YlOrRd",
    )

    fig.colorbar(
        hexbin,
        ax=ax,
        label="Serious or fatal collisions (%)",
    )

    ax.set(
        title="Geographical variation in collision severity",
        xlabel="Longitude (degrees)",
        ylabel="Latitude (degrees)",
    )

    ax.set_aspect(1.7)
    fig.tight_layout()

    return fig, ax


def plot_calibration(
    calibration_results: dict[str, pd.DataFrame],
    output_path: Path | None = None,
    axis_limits: tuple[float, float] = (0.0, 1.0),
) -> tuple[Figure, Axes]:
    """Plot predicted versus observed probabilities.

    Parameters
    ----------
    calibration_results : dict[str, pd.DataFrame]
        Model names mapped to their calibration summary tables.
        Each table must contain mean_predicted, mean_actual
        and count columns.
    output_path : Path or None, default=None
        Optional destination for saving the figure.
    axis_limits : tuple[float, float], default=(0.0, 1.0)
        Common lower and upper probability limits for both axes.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib figure and axes objects.

    Raises
    ------
    ValueError
        If no calibration results are supplied, a table is
        empty or missing required columns, or axis limits
        are invalid.
    """
    if not calibration_results:
        raise ValueError("Calibration results must not be empty.")

    lower, upper = axis_limits

    if not 0 <= lower < upper <= 1:
        raise ValueError(
            "Axis limits must satisfy 0 <= lower < upper <= 1."
        )

    required_columns = {
        "mean_predicted",
        "mean_actual",
        "count",
    }

    for model_name, calibration in calibration_results.items():
        if calibration.empty:
            raise ValueError(
                f"Calibration table for {model_name} is empty."
            )

        if not required_columns.issubset(calibration.columns):
            raise ValueError(
                f"Missing calibration columns for {model_name}."
            )

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
        linewidth=1.5,
        label="Perfect calibration",
    )

    markers = {
        "Benchmark": "D",
        "GLM": "o",
        "LightGBM": "s",
    }

    for model_name, calibration in calibration_results.items():
        ordered = calibration.sort_values("mean_predicted")
        single_point = len(ordered) == 1

        ax.plot(
            ordered["mean_predicted"],
            ordered["mean_actual"],
            marker=markers.get(model_name, "o"),
            markersize=7 if single_point else 5,
            linestyle="None" if single_point else "-",
            linewidth=1.8,
            zorder=5 if single_point else 3,
            label=model_name,
        )

    ax.set(
        title="Predicted versus observed collision severity",
        xlabel="Mean predicted probability",
        ylabel="Observed serious or fatal collision proportion",
        xlim=axis_limits,
        ylim=axis_limits,
    )

    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

    return fig, ax


def plot_feature_importance(
    importance_results: dict[str, pd.DataFrame],
    output_path: Path | None = None,
    reference_model: str = "LightGBM",
) -> tuple[Figure, Axes]:
    """Compare permutation feature importance across fitted models.

    Parameters
    ----------
    importance_results : dict[str, pd.DataFrame]
        Model names mapped to feature importance tables.
        Each table must contain feature, importance_mean
        and importance_std columns.
    output_path : Path or None, default=None
        Optional destination for saving the figure.
    reference_model : str, default="LightGBM"
        Model used to determine the predictor ordering.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib figure and axes objects.

    Raises
    ------
    ValueError
        If results are empty, required columns are missing,
        predictor names are duplicated, models contain
        different predictors, importance statistics are
        invalid or the reference model is absent.
    """
    if not importance_results:
        raise ValueError("Importance results must not be empty.")

    if reference_model not in importance_results:
        raise ValueError("Reference model must be present.")

    required_columns = {
        "feature",
        "importance_mean",
        "importance_std",
    }

    for model_name, importance in importance_results.items():
        if importance.empty:
            raise ValueError(
                f"Importance table for {model_name} is empty."
            )

        if not required_columns.issubset(importance.columns):
            raise ValueError(
                f"Missing importance columns for {model_name}."
            )

        if not importance["feature"].is_unique:
            raise ValueError(
                f"Duplicate predictors for {model_name}."
            )

        statistics = importance[
            ["importance_mean", "importance_std"]
        ].to_numpy(dtype=float)

        if not np.isfinite(statistics).all():
            raise ValueError(
                f"Non-finite importance values for {model_name}."
            )

        if (importance["importance_std"] < 0).any():
            raise ValueError(
                f"Negative importance standard deviation "
                f"for {model_name}."
            )

    feature_order = (
        importance_results[reference_model]
        .sort_values("importance_mean", ascending=False)
        ["feature"]
        .tolist()
    )

    for model_name, importance in importance_results.items():
        if set(importance["feature"]) != set(feature_order):
            raise ValueError(
                f"Predictor mismatch for {model_name}."
            )

    labels = {
        "latitude": "Latitude",
        "longitude": "Longitude",
        "date": "Date",
        "time": "Time",
        "speed_limit": "Speed limit",
        "first_road_class": "First road class",
        "second_road_class": "Second road class",
        "light_conditions": "Light conditions",
        "urban_or_rural_area": "Urban or rural area",
    }

    colours = {
        "GLM": "tab:orange",
        "LightGBM": "tab:green",
    }

    fig, ax = plt.subplots(figsize=(10, 7))

    positions = np.arange(len(feature_order))
    n_models = len(importance_results)
    bar_height = 0.8 / n_models

    for i, (model_name, importance) in enumerate(
        importance_results.items()
    ):
        ordered = (
            importance.set_index("feature")
            .loc[feature_order]
        )

        offset = (
            i - (n_models - 1) / 2
        ) * bar_height

        ax.barh(
            positions + offset,
            ordered["importance_mean"],
            height=bar_height,
            xerr=ordered["importance_std"],
            color=colours.get(model_name),
            capsize=3,
            label=model_name,
        )

    ax.set_yticks(
        positions,
        labels=[
            labels.get(feature, feature)
            for feature in feature_order
        ],
    )

    ax.invert_yaxis()

    ax.axvline(
        0,
        color="grey",
        linewidth=1,
    )

    ax.set(
        title="Permutation feature importance by model",
        xlabel="Mean increase in validation log loss",
        ylabel="Predictor",
    )

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

    return fig, ax


def plot_partial_dependence(
    results: pd.DataFrame,
    feature: str,
    output_path: Path | None = None,
    axis_limits: tuple[float, float] = (0.15, 0.35),
) -> tuple[Figure, Axes]:
    """Compare partial dependence profiles for GLM and LightGBM.

    Parameters
    ----------
    results : pd.DataFrame
        Partial dependence results containing model, feature,
        value and mean_prediction columns.
    feature : str
        Predictor to visualise.
    output_path : Path or None, optional
        Destination for the saved figure.
    axis_limits : tuple of float, optional
        Lower and upper probability limits.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib figure and axes.
    """
    required_columns = {
        "model",
        "feature",
        "value",
        "mean_prediction",
    }

    if not required_columns.issubset(results.columns):
        raise ValueError(
            "Missing required partial dependence columns."
        )

    if results.empty:
        raise ValueError("Results must not be empty.")

    lower, upper = axis_limits

    if not 0 <= lower < upper <= 1:
        raise ValueError(
            "Axis limits must satisfy 0 <= lower < upper <= 1."
        )

    feature_labels = {
        "latitude": "Latitude (degrees north)",
        "longitude": "Longitude (degrees)",
        "date": "Collision date",
        "speed_limit": "Speed limit (mph)",
        "second_road_class": "Second road classification",
    }

    if feature not in feature_labels:
        raise ValueError(f"Unsupported predictor: {feature}")

    data = results.loc[
        results["feature"] == feature
    ].copy()

    if data.empty:
        raise ValueError(
            f"No partial dependence results for {feature}."
        )

    models = ["GLM", "LightGBM"]

    if set(data["model"]) != set(models):
        raise ValueError(
            "Results must contain GLM and LightGBM."
        )

    if data[["value", "mean_prediction"]].isna().any().any():
        raise ValueError(
            "Partial dependence results contain missing values."
        )

    data["mean_prediction"] = pd.to_numeric(
        data["mean_prediction"],
        errors="raise",
    )

    probabilities = data["mean_prediction"].to_numpy()

    if not np.isfinite(probabilities).all():
        raise ValueError("Predictions must be finite.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(
            "Predictions must be between zero and one."
        )

    if feature == "date":
        data["value"] = pd.to_datetime(
            data["value"],
            errors="raise",
        )
    else:
        data["value"] = pd.to_numeric(
            data["value"],
            errors="raise",
        )

        if not np.isfinite(data["value"].to_numpy()).all():
            raise ValueError("Grid values must be finite.")

    if data["value"].isna().any():
        raise ValueError("Grid values must not be missing.")

    if data.duplicated(["model", "value"]).any():
        raise ValueError(
            "Duplicate grid values within a model."
        )

    profiles = {
        model: data.loc[
            data["model"] == model
        ].sort_values("value")
        for model in models
    }

    if not np.array_equal(
        profiles["GLM"]["value"].to_numpy(),
        profiles["LightGBM"]["value"].to_numpy(),
    ):
        raise ValueError(
            "Both models must use identical grid values."
        )

    if probabilities.min() < lower or probabilities.max() > upper:
        raise ValueError(
            "Axis limits would exclude predictions."
        )

    colours = {
        "GLM": "tab:orange",
        "LightGBM": "tab:green",
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    if feature == "second_road_class":
        road_labels = {
            -1: "Missing",
            0: "Not at junction",
            1: "Motorway",
            2: "A(M)",
            3: "A road",
            4: "B road",
            5: "C road",
            6: "Unclassified",
            9: "Unknown",
        }

        values = profiles["GLM"]["value"].tolist()

        positions = np.arange(len(values))
        width = 0.36

        for i, model in enumerate(models):
            offset = (i - 0.5) * width

            ax.bar(
                positions + offset,
                profiles[model]["mean_prediction"],
                width=width,
                label=model,
                color=colours[model],
            )

        ax.set_xticks(positions)

        ax.set_xticklabels(
            [
                road_labels.get(value, str(value))
                for value in values
            ],
            rotation=30,
            ha="right",
        )

    else:
        for model in models:
            profile = profiles[model]

            if feature == "date":
                ax.step(
                    profile["value"],
                    profile["mean_prediction"],
                    where="post",
                    label=model,
                    color=colours[model],
                    linewidth=2,
                )

            else:
                ax.plot(
                    profile["value"],
                    profile["mean_prediction"],
                    label=model,
                    color=colours[model],
                    linewidth=2,
                    marker=(
                        "o" if feature == "speed_limit"
                        else None
                    ),
                )

        if feature == "date":
            ax.xaxis.set_major_locator(
                mdates.YearLocator()
            )

            ax.xaxis.set_major_formatter(
                mdates.DateFormatter("%Y")
            )

        elif feature == "speed_limit":
            ax.set_xticks(
                profiles["GLM"]["value"].to_numpy()
            )

    ax.set(
        title=(
            "Partial dependence: "
            f"{feature.replace('_', ' ').capitalize()}"
        ),
        xlabel=feature_labels[feature],
        ylabel="Mean predicted severity probability",
    )

    if feature == "second_road_class":
        ax.set_ylim(0, upper)
    else:
        ax.set_ylim(lower, upper)

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

    return fig, ax

# While completing the report, an additional
# plot of collision severity by speed limit and
# area type made sense, so is written here


def plot_severity_by_speed_and_area(
    df: pd.DataFrame,
    output_path: Optional[Union[str, PathLike]] = None,
) -> Tuple[Figure, Axes]:
    """Compare collision severity by speed limit and area type.

    Parameters
    ----------
    df : pd.DataFrame
        Collision data containing speed limit, area type and
        binary collision severity.
    output_path : str or PathLike, optional
        Location at which to save the figure.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib figure and axes.
    """
    required_columns = {
        "speed_limit",
        "urban_or_rural_area",
        "serious_or_fatal",
    }

    if not required_columns.issubset(df.columns):
        raise ValueError("Required columns are missing.")

    if df.empty:
        raise ValueError("Input data must not be empty.")

    if not df["serious_or_fatal"].isin([0, 1]).all():
        raise ValueError("Collision severity must be binary.")

    plot_data = df.loc[
        df["urban_or_rural_area"].isin([1, 2])
    ].copy()

    if plot_data.empty:
        raise ValueError("No urban or rural observations found.")

    summary = (
        plot_data.groupby(
            ["speed_limit", "urban_or_rural_area"]
        )["serious_or_fatal"]
        .mean()
        .unstack()
        .reindex(columns=[1, 2])
        .sort_index()
        .mul(100)
    )

    summary.columns = ["Urban", "Rural"]

    fig, ax = plt.subplots(figsize=(10, 6))

    summary.plot(
        kind="bar",
        ax=ax,
        color=["#4477AA", "#EE9944"],
        width=0.75,
        rot=0,
    )

    ax.set(
        title="Collision severity by speed limit and area type",
        xlabel="Speed limit (mph)",
        ylabel="Serious or fatal collisions (%)",
    )

    ax.set_ylim(bottom=0)
    ax.legend(title="Area type")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()

    if output_path is not None:
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

    return fig, ax

# Again similar to above, another plot
# regarding unkown variables made sense for the
# report, so is included here


def plot_severity_by_unknown_count(
    df: pd.DataFrame,
    unknown_categories: dict[str, int],
    output_path: Optional[Union[str, PathLike]] = None,
) -> Tuple[Figure, Axes]:
    """Plot collision severity by number of encoded unknown values.

    Parameters
    ----------
    df : pd.DataFrame
        Collision data containing categorical predictors and
        binary collision severity.
    unknown_categories : dict[str, int]
        Mapping of categorical variables to their unknown codes.
    output_path : str or PathLike, optional
        Location at which to save the figure.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib figure and axes.
    """
    if not unknown_categories:
        raise ValueError("Unknown categories must not be empty.")

    required_columns = set(unknown_categories) | {
        "serious_or_fatal"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError("Required columns are missing.")

    if df.empty:
        raise ValueError("Input data must not be empty.")

    if not df["serious_or_fatal"].isin([0, 1]).all():
        raise ValueError("Collision severity must be binary.")

    unknown_indicators = pd.DataFrame({
        feature: df[feature].eq(code)
        for feature, code in unknown_categories.items()
    })

    unknown_count = unknown_indicators.sum(axis=1)

    summary = (
        df.assign(unknown_count=unknown_count)
        .groupby("unknown_count")["serious_or_fatal"]
        .mean()
        .sort_index()
        .mul(100)
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        summary.index,
        summary.values,
        color="#4477AA",
        width=0.7,
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4,
    )

    ax.set(
        title="Collision severity by number of encoded unknown values",
        xlabel="Number of encoded unknown values",
        ylabel="Serious or fatal collisions (%)",
    )

    ax.set_xticks(summary.index)
    ax.set_ylim(0, max(1.0, summary.max() * 1.15))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()

    if output_path is not None:
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

    return fig, ax

# LGBM and GLM training and CV log loss
# plot for report


def plot_hyperparameter_search(
    results: pd.DataFrame,
    benchmark_log_loss: float,
    output_path: Optional[Union[str, PathLike]] = None,
) -> Tuple[Figure, Axes]:
    """Plot training and cross-validation loss across configurations.

    Parameters
    ----------
    results : pd.DataFrame
        Hyperparameter search results containing mean training
        and cross-validation log loss.
    benchmark_log_loss : float
        Mean cross-validation log loss of the benchmark.
    output_path : str or PathLike, optional
        Destination of the saved figure.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib figure and axes.
    """
    required_columns = {
        "mean_train_log_loss",
        "mean_cv_log_loss",
    }

    missing_columns = required_columns - set(results.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if results.empty:
        raise ValueError("Search results must not be empty.")

    losses = results[
        ["mean_train_log_loss", "mean_cv_log_loss"]
    ].to_numpy(dtype=float)

    if not np.isfinite(losses).all():
        raise ValueError("Log loss values must be finite.")

    if (losses < 0).any():
        raise ValueError("Log loss values must be non-negative.")

    if not np.isfinite(benchmark_log_loss) or benchmark_log_loss < 0:
        raise ValueError("Benchmark log loss must be finite and non-negative.")

    # Identify the configuration with the lowest CV log loss.
    best = results.iloc[
        results["mean_cv_log_loss"].to_numpy().argmin()
    ]

    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot all evaluated configurations.
    ax.scatter(
        results["mean_train_log_loss"],
        results["mean_cv_log_loss"],
        color="#4477AA",
        alpha=0.65,
        s=45,
        label="Evaluated configurations",
    )

    # Highlight the selected configuration.
    ax.scatter(
        best["mean_train_log_loss"],
        best["mean_cv_log_loss"],
        color="#228833",
        marker="*",
        s=220,
        edgecolor="black",
        linewidth=0.7,
        zorder=5,
        label="Selected configuration",
    )

    # Add benchmark reference.
    ax.axhline(
        benchmark_log_loss,
        color="grey",
        linestyle="--",
        linewidth=1.5,
        label="Benchmark CV log loss",
    )

    # Add equal training and CV loss reference.
    lower = max(0, losses.min() - 0.005)
    upper = max(losses.max(), benchmark_log_loss) + 0.005

    ax.plot(
        [lower, upper],
        [lower, upper],
        color="grey",
        linestyle=":",
        linewidth=1.2,
        label="Equal training and CV loss",
    )

    ax.set(
        title="LightGBM hyperparameter search",
        xlabel="Mean training log loss",
        ylabel="Mean cross-validation log loss",
        xlim=(lower, upper),
        ylim=(
            max(
                0,
                results["mean_cv_log_loss"].min() - 0.003,
            ),
            max(
                results["mean_cv_log_loss"].max(),
                benchmark_log_loss,
            ) + 0.003,
        ),
    )

    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()

    if output_path is not None:
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

    return fig, ax
