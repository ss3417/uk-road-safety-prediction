import joblib
import matplotlib.pyplot as plt
import pandas as pd

from road_safety.data import PROJECT_ROOT
from road_safety.evaluation import (
    calculate_calibration,
    evaluate_predictions,
)
from road_safety.modelling import (
    RESULTS_DIR,
    build_baseline_model,
    split_data,
)
from road_safety.plotting import plot_calibration
from road_safety.preprocessing import PREPARED_DATA_PATH


FIGURES_DIR = PROJECT_ROOT / "figures"


def main() -> None:
    """Evaluate fitted models on the held-out validation sample."""
    glm_path = RESULTS_DIR / "glm_model.joblib"
    lgbm_path = RESULTS_DIR / "lgbm_model.joblib"

    for model_path in (glm_path, lgbm_path):
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Fitted model not found: {model_path}. "
                "Complete model training before evaluation."
            )

    data = pd.read_parquet(PREPARED_DATA_PATH)

    X_train, X_val, y_train, y_val = split_data(data)

    print(f"Training observations: {len(X_train):,}")
    print(f"Validation observations: {len(X_val):,}")

    print(
        f"Training severity proportion: "
        f"{y_train.mean():.6f}"
    )
    print(
        f"Validation severity proportion: "
        f"{y_val.mean():.6f}"
    )

    baseline = build_baseline_model()
    baseline.fit(X_train, y_train)

    models = {
        "Benchmark": baseline,
        "GLM": joblib.load(glm_path),
        "LightGBM": joblib.load(lgbm_path),
    }

    metric_results = {}
    calibration_results = {}

    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")

        positive_class_index = list(model.classes_).index(1)

        probabilities = pd.Series(
            model.predict_proba(X_val)[:, positive_class_index],
            index=X_val.index,
            name="predicted_probability",
        )

        metric_results[model_name] = evaluate_predictions(
            y_val,
            probabilities,
        )

        calibration_results[model_name] = calculate_calibration(
            y_val,
            probabilities,
            n_bins=10,
        )

    metrics = pd.DataFrame.from_dict(
        metric_results,
        orient="index",
    )

    metrics.index.name = "model"

    print("\nValidation performance:")
    print(metrics.to_string(float_format=lambda x: f"{x:.6f}"))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(
        RESULTS_DIR / "validation_metrics.csv"
    )

    calibration = pd.concat(
        calibration_results,
        names=["model", "bin"],
    ).reset_index()

    calibration.to_csv(
        RESULTS_DIR / "calibration_results.csv",
        index=False,
    )

    fig, _ = plot_calibration(
        calibration_results,
        output_path=FIGURES_DIR / "model_calibration.png",
    )

    plt.close(fig)

    fig, _ = plot_calibration(
        calibration_results,
        output_path=FIGURES_DIR / "model_calibration_zoomed.png",
        axis_limits=(0.10, 0.45),
    )

    plt.close(fig)

    print("\nModel evaluation complete.")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
