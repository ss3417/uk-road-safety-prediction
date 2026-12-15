from time import perf_counter

import joblib
import pandas as pd

from road_safety.interpretability import (
    calculate_feature_importance,
)
from road_safety.modelling import (
    RANDOM_STATE,
    RESULTS_DIR,
    split_data,
)
from road_safety.preprocessing import PREPARED_DATA_PATH


N_REPEATS = 10


def main() -> None:
    """Interpret fitted models using held-out validation data."""
    glm_path = RESULTS_DIR / "glm_model.joblib"
    lgbm_path = RESULTS_DIR / "lgbm_model.joblib"

    for model_path in (glm_path, lgbm_path):
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Fitted model not found: {model_path}. "
                "Complete model training before interpretation."
            )

    data = pd.read_parquet(PREPARED_DATA_PATH)

    _, X_val, _, y_val = split_data(data)

    print(f"Validation observations: {len(X_val):,}")
    print(f"Original predictors: {X_val.shape[1]}")
    print(f"Permutation repetitions: {N_REPEATS}")

    models = {
        "GLM": joblib.load(glm_path),
        "LightGBM": joblib.load(lgbm_path),
    }

    importance_results = {}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for model_name, model in models.items():
        print(
            f"\nCalculating permutation importance for {model_name}...",
            flush=True,
        )

        start_time = perf_counter()

        importance = calculate_feature_importance(
            model=model,
            X=X_val,
            y=y_val,
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE,
        )

        elapsed_time = perf_counter() - start_time

        importance_results[model_name] = importance

        print(f"\n{model_name} feature importance:")
        print(
            importance.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        print(f"\nElapsed time: {elapsed_time:.2f} seconds")

        importance.to_csv(
            RESULTS_DIR
            / f"{model_name.lower()}_feature_importance.csv",
            index=False,
        )

    combined_importance = pd.concat(
        importance_results,
        names=["model", "rank"],
    ).reset_index()

    combined_importance["rank"] += 1

    combined_importance.to_csv(
        RESULTS_DIR / "feature_importance.csv",
        index=False,
    )

    print("\nFeature importance analysis complete.")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
