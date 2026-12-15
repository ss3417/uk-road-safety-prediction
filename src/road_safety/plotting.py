from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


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
