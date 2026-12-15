import matplotlib.pyplot as plt
import pandas as pd

from road_safety.data import PROJECT_ROOT
from road_safety.modelling import RESULTS_DIR
from road_safety.plotting import (
    plot_feature_importance,
    plot_partial_dependence,
)


FIGURES_DIR = PROJECT_ROOT / "figures"


def main() -> None:
    """Generate model interpretation figures."""
    importance_path = RESULTS_DIR / "feature_importance.csv"
    pdp_path = RESULTS_DIR / "partial_dependence.csv"

    for path in (importance_path, pdp_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required results file not found: {path}"
            )

    importance = pd.read_csv(importance_path)

    importance_results = {
        model: importance.loc[
            importance["model"] == model
        ].copy()
        for model in ("GLM", "LightGBM")
    }

    importance_output = (
        FIGURES_DIR / "feature_importance.png"
    )

    fig, _ = plot_feature_importance(
        importance_results,
        output_path=importance_output,
        reference_model="LightGBM",
    )

    plt.close(fig)

    print(f"Saved: {importance_output}")

    top_features = (
        importance.loc[
            importance["model"] == "LightGBM"
        ]
        .sort_values("rank")
        .head(5)["feature"]
        .tolist()
    )

    if len(set(top_features)) != 5:
        raise ValueError(
            "Expected five unique LightGBM predictors."
        )

    pdp_results = pd.read_csv(pdp_path)

    for feature in top_features:
        output_path = (
            FIGURES_DIR
            / f"partial_dependence_{feature}.png"
        )

        fig, _ = plot_partial_dependence(
            results=pdp_results,
            feature=feature,
            output_path=output_path,
        )

        plt.close(fig)

        print(f"Saved: {output_path}")

    print("\nAll interpretation figures generated.")


if __name__ == "__main__":
    main()
