import matplotlib.pyplot as plt
import pandas as pd

from road_safety.data import PROJECT_ROOT
from road_safety.modelling import RESULTS_DIR
from road_safety.plotting import plot_hyperparameter_search


def main() -> None:
    """Generate the LightGBM hyperparameter search figure."""
    figures_dir = PROJECT_ROOT / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    lgbm_results = pd.read_csv(
        RESULTS_DIR / "lgbm_cv_results.csv"
    )

    baseline_results = pd.read_csv(
        RESULTS_DIR / "baseline_cv_results.csv"
    )

    benchmark_log_loss = float(
        baseline_results["log_loss"].mean()
    )

    fig, _ = plot_hyperparameter_search(
        results=lgbm_results,
        benchmark_log_loss=benchmark_log_loss,
        output_path=figures_dir / "lgbm_hyperparameter_search.png",
    )

    plt.close(fig)


if __name__ == "__main__":
    main()
