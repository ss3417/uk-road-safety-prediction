# UK Road Safety: Predicting Collision Severity

## Project overview

This project investigates whether observable road, geographical and temporal characteristics can predict the severity of recorded personal injury collisions in Great Britain.

The analysis uses publicly available STATS19 road safety data published by the UK Department for Transport (DfT), covering the period 2021–2025.

### Research question

To what extent can observable road, geographical and temporal characteristics predict the severity of road collisions in Great Britain, and what insights can these predictions provide for road safety policy?

The prediction problem is formulated as a binary classification task:

- **0:** Slight collision.
- **1:** Serious or fatal collision.

The project compares the predictive performance and interpretability of three models:

- An intercept-only probability benchmark.
- A regularised Generalised Linear Model (GLM).
- A Light Gradient Boosting Machine (LightGBM).

The analysis is conditional on a recorded personal injury collision occurring. It does not estimate the unconditional probability of a collision or establish causal relationships between predictors and collision severity.

## Getting started

### 1. Environment setup

The project uses Pixi for reproducible dependency and environment management.

Install Pixi by following the instructions at:

https://pixi.sh/

From the root directory of the repository, run:

```bash
pixi install --locked
```

This installs the required dependencies and the project's Python package in editable mode.

The `pixi.lock` file records the resolved environment dependencies, supporting reproducibility across the configured platforms.

### 2. Obtain and verify the raw data

Run:

```bash
pixi run download-data
```

If the original raw datasets are already present in `data/raw/`, their SHA-256 checksums are verified and the files are preserved.

If the files are absent, the command attempts to download them from the official DfT source.

The original dataset snapshot should be used wherever possible because the DfT's rolling five-year download files may change following subsequent releases.

### 3. Run the unit tests

```bash
pixi run test
```

The test suite verifies the behaviour of the reusable data loading, preprocessing, feature engineering, modelling, evaluation and interpretability components.

### 4. Exploratory data analysis and data preparation

Open `notebooks/eda_cleaning.ipynb` in VS Code or another compatible Jupyter notebook interface.

Select the Python interpreter associated with the project's Pixi environment as the Jupyter kernel.

Restart the kernel and run all notebook cells sequentially.

This reproduces the exploratory analysis, applies the data cleaning procedures and generates:

```text
data/prepared.parquet
```

The prepared dataset is validated by comparing the cleaned DataFrame with the reloaded Parquet file.

### 5. Model training and hyperparameter tuning

Scikit-learn uses negative log loss during hyperparameter optimisation because its search procedures maximise scoring functions. Reported mean log loss values are expressed as positive losses, whereas individual fold scores retain scikit-learn's negative scoring convention.

To train and tune both models:

```bash
pixi run train
```

Alternatively, train each model independently:

```bash
pixi run train-glm
pixi run train-lgbm
```

The training workflow loads the prepared dataset, constructs the reproducible training and validation split, evaluates the benchmark and conducts cross-validated hyperparameter tuning.

The best-performing specifications are automatically refitted on the complete training sample.

Cross-validation results and fitted model artefacts are saved in `results/`.

### 6. Model evaluation and interpretation

After both models have been trained, run:

```bash
pixi run analyse
```

This executes the complete post-training analysis, including:

- Held-out validation metrics.
- Calibration analysis and visualisation.
- Permutation feature importance.
- Partial dependence calculations.
- Comparative interpretation figures.
- LightGBM hyperparameter search visualisation.

The individual analytical stages can also be executed separately using the Pixi tasks documented below.

### Reproduction using existing artefacts

If the supplied `data/prepared.parquet` file is available, model training can be performed without rerunning the EDA notebook.

If the fitted model artefacts and saved cross-validation results are also available and correspond to the supplied dataset and model configuration, the complete post-training analysis can be reproduced without retraining:

```bash
pixi install --locked
pixi run analyse
```

Only trusted fitted model artefacts should be loaded, as Joblib deserialisation can execute arbitrary code.

For full end-to-end reproduction, follow all six stages above.

## Available Pixi tasks

| Command | Description |
|---|---|
| `pixi run download-data` | Download or verify the original raw datasets. |
| `pixi run test` | Execute the complete unit test suite. |
| `pixi run lint` | Execute the configured pre-commit checks. |
| `pixi run train` | Train and tune both predictive models. |
| `pixi run train-glm` | Train and tune the regularised GLM. |
| `pixi run train-lgbm` | Train and tune LightGBM. |
| `pixi run evaluate` | Generate validation metrics and calibration plots. |
| `pixi run importance` | Calculate permutation feature importance. |
| `pixi run plot-model-selection` | Generate the LightGBM hyperparameter search visualisation using saved cross-validation results. |
| `pixi run pdp` | Generate prerequisite evaluation and importance results before calculating partial dependence. |
| `pixi run plot-interpretability` | Generate interpretation results and corresponding figures. |
| `pixi run analyse` | Execute the complete post-training evaluation, interpretation and model selection visualisation workflow. |

Task dependencies ensure that validation metrics and permutation feature importance are generated before partial dependence is calculated. The interpretation plotting task subsequently generates the corresponding figures.

The model selection visualisation uses the saved cross-validation results. Training and post-training analysis are intentionally separated to avoid unnecessary repetition of computationally expensive hyperparameter searches.

## Data

### Data source

Department for Transport (DfT), Road Safety Open Data:

https://www.gov.uk/government/statistical-data-sets/road-safety-open-data

The project uses three related datasets covering 2021–2025.

| Dataset | Observations | Variables |
|---|---:|---:|
| Collisions | 513,801 | 44 |
| Vehicles | 937,265 | 32 |
| Casualties | 652,821 | 24 |

The collision dataset contains collision-level information, including severity, location, road characteristics and environmental conditions.

The vehicle dataset contains information about vehicles and drivers involved in each collision.

The casualty dataset contains information about individuals injured or killed in each collision.

The datasets are linked through the `collision_index` identifier.

All three datasets were acquired and investigated during the initial exploratory analysis. Following iterative refinement of the research question, the final prediction problem uses only collision-level predictors.

Vehicle and casualty characteristics are excluded to maintain the focus on observable road, geographical and temporal characteristics and reduce the risk of incorporating information arising from the collision itself, corresponding to data leakage.

### Manual data acquisition

Alternatively, download the three datasets from the "Latest 5 years of data" section of the DfT website.

The direct download links are:

- [Collisions](https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-last-5-years.csv)
- [Vehicles](https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-vehicle-last-5-years.csv)
- [Casualties](https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-casualty-last-5-years.csv)

Rename and store the files as follows:

```text
data/
└── raw/
    ├── collisions.csv
    ├── vehicles.csv
    ├── casualties.csv
    └── data_guide.xlsx
```

The accompanying DfT data guide provides definitions and coding conventions for the variables. It is retained as reference documentation and is not required by the automated data-loading functions.

The original CSV files and Excel data guide are excluded from Git due to their file size but are included in the submitted project archive to preserve their original dataset snapshot.

### Data loading

The raw datasets are loaded using the `load_data()` function defined in `src/road_safety/data.py`.

```python
from road_safety.data import load_data

datasets = load_data()

collisions = datasets["collisions"]
vehicles = datasets["vehicles"]
casualties = datasets["casualties"]
```

Collision identifiers and reference numbers are explicitly loaded as strings to preserve their original formatting, including leading zeros.

The loading function does not perform data cleaning, merging or feature engineering.

### Data integrity and versioning

SHA-256 checksums of the original datasets are recorded in `src/road_safety/data.py`.

Checksums are verified during both data acquisition and loading to prevent modified or incomplete datasets from being used silently.

Downloads are initially written to temporary files and are only moved to their final destinations after successful checksum verification.

Existing valid files are preserved by default.

The DfT provides rolling five-year datasets. Consequently, the contents of the source files may change following future releases or historical revisions.

Exact reproduction requires the original 2021–2025 dataset snapshot. Checksum verification detects changes but does not recover previous dataset versions.

## Exploratory data analysis and data preparation

Exploratory data analysis is conducted in `notebooks/eda_cleaning.ipynb`.

The notebook documents the iterative development of the prediction problem, including:

- Initial data exploration and relational integrity checks.
- Investigation of missing values, duplicate observations and invalid measurements.
- Analysis of the target distribution and class imbalance.
- Temporal, geographical, univariate and multivariate analysis.
- Investigation of reporting-related information and potential target leakage.
- Feature selection and justification of data cleaning decisions.

Reusable cleaning and saving functions are implemented separately in `src/road_safety/preprocessing.py`.

### Prepared dataset

| Property | Description |
|---|---|
| Original collision observations | 513,801 |
| Prepared collision observations | 513,745 |
| Removed observations | 56 |
| Retained predictors | 9 |
| Total variables | 11 |
| Target | `serious_or_fatal` |
| Positive class | Serious or fatal collision |
| Negative class | Slight collision |
| Positive class observations | 124,348 |
| Negative class observations | 389,397 |
| Positive class proportion | 24.20% |
| Explicit missing values | 0 |
| File format | Apache Parquet |

Observations with invalid speed limits or missing geographical coordinates are excluded.

Recognised categorical codes representing missing, unknown or structurally distinct observations are preserved.

The prepared dataset contains the cleaned predictors before model-specific feature engineering.

A complete description of the prepared variables, categorical codes, cleaning decisions and dataset limitations is provided in [`data/prepared_data_guide.md`](data/prepared_data_guide.md).

### Retained predictors

| Predictor | Description |
|---|---|
| `date` | Collision date. |
| `time` | Collision time. |
| `latitude` | Geographical latitude. |
| `longitude` | Geographical longitude. |
| `speed_limit` | Posted speed limit. |
| `first_road_class` | Classification of the first road. |
| `second_road_class` | Classification of the second road. |
| `light_conditions` | Recorded lighting conditions. |
| `urban_or_rural_area` | Urban or rural classification. |

The collision identifier is retained for observation identification but is excluded from the model predictors.

### Data validation

The preprocessing implementation validates the required schema, collision identifiers, geographical coordinates, severity codes, temporal values and categorical codes.

Parquet round-trip validation confirms that saving and reloading the prepared dataset preserves its values, schema and data types, which can be seen in the EDA notebook.

## Feature engineering

Feature engineering is implemented in `src/road_safety/feature_engineering.py`.

Separate preprocessing pipelines are constructed for the GLM and LightGBM to accommodate their different modelling properties.

### GLM preprocessing

The GLM preprocessing pipeline includes:

- Extraction of year, month, day of the week and hour from temporal variables.
- Cyclical encoding of hour and month.
- Standardisation and second-degree polynomial expansion of geographical coordinates.
- One-hot encoding of categorical predictors.
- Interaction features between speed limit and area classification, lighting conditions and area classification, and speed limit and first road classification.

A custom scikit-learn-compatible `CyclicalEncoder` transformer is implemented to represent periodic temporal variables using sine and cosine transformations.

The transformer supports the standard `fit` and `transform` interface and is covered by unit tests.

### LightGBM preprocessing

The LightGBM preprocessing pipeline includes:

- Extraction of year, month, day of the week and hour.
- Preservation of numerical geographical and speed-limit predictors.
- Conversion of categorical predictors into pandas categorical data types for native categorical handling.

LightGBM can learn nonlinear relationships and interactions through its tree-based structure. Consequently, the explicit polynomial and interaction transformations used for the GLM are not required.

### Pipeline design

Model-specific preprocessing and estimation are combined using scikit-learn pipelines.

Learned preprocessing transformations are fitted within the cross-validation training folds rather than on the complete dataset before cross-validation.

This reduces the risk of information leakage during model fitting and ensures that consistent transformations are applied during training and prediction.

## Modelling methodology

The modelling implementation is located in `src/road_safety/modelling.py`.

The main training workflow is executed through `model_training.py`.

### Training and validation split

The prepared dataset is partitioned using a reproducible stratified random split.

| Sample | Observations | Proportion |
|---|---:|---:|
| Training | 410,996 | 80% |
| Validation | 102,749 | 20% |
| Total | 513,745 | 100% |

Stratification preserves approximately the same target class proportions in both samples, since there is a class imbalance.

Hyperparameter selection is conducted using the training sample only.

The held-out validation sample is used to assess the fitted models' predictive performance and interpretability.

### Benchmark model

A `DummyClassifier` using the prior strategy provides an intercept-only probability benchmark.

The predicted probability of a serious or fatal collision is the positive class proportion estimated from the relevant training sample.

The benchmark establishes whether the predictive models provide improvements over a model without explanatory predictors.

### Generalised Linear Model

The GLM is implemented as regularised logistic regression with elastic net regularisation.

The model uses the SAGA solver, a convergence tolerance of `1e-4` and a maximum of 5,000 iterations.

### LightGBM

LightGBM is implemented as a gradient-boosted decision tree classifier with a binary classification objective.

The model accommodates nonlinear relationships, interactions and heterogeneous numerical and categorical predictors.

Native categorical handling is used for the relevant categorical features.

### Hyperparameter tuning

Both predictive models are tuned using five-fold stratified cross-validation with shuffled folds.

Mean cross-validation log loss is the primary hyperparameter selection criterion. ROC-AUC is recorded as a complementary measure of discrimination. Other measures are introduced later for evaluation.

The selected specification is automatically refitted on the complete training sample.

#### GLM hyperparameter search

The GLM uses exhaustive grid search.

| Hyperparameter | Candidate values |
|---|---|
| `C` | 0.001, 0.01, 0.1, 1.0 |
| `l1_ratio` | 0.0, 0.5, 1.0 |

`C` represents inverse regularisation strength. Smaller values imply stronger regularisation.

An `l1_ratio` of zero corresponds to L2 regularisation, one corresponds to L1 regularisation, and intermediate values combine both penalties.

The search evaluates 12 parameter combinations across five folds, producing 60 cross-validation fits followed by the final refit.

#### LightGBM hyperparameter search

LightGBM uses randomised hyperparameter search.

| Hyperparameter | Candidate values |
|---|---|
| `learning_rate` | 0.01, 0.025, 0.05, 0.1, 0.2 |
| `n_estimators` | 100, 200, 400, 600, 800 |
| `num_leaves` | 15, 31, 63, 127 |
| `min_child_weight` | 0.001, 0.1, 1.0, 10.0, 50.0 |

The search evaluates 50 randomly selected parameter combinations from 500 possible combinations.

Five-fold cross-validation produces 250 cross-validation fits followed by the final refit.

### Reproducibility controls

The modelling workflow uses a fixed random seed of 42 for data splitting, cross-validation, stochastic estimation and randomised hyperparameter search where applicable.

LightGBM uses deterministic training settings.

The hyperparameter search executes with one outer search worker, while LightGBM uses four internal workers.

Cross-validation results are retained to support comparison of candidate specifications, assessment of generalisation gaps and reproducibility of model selection.

## Model evaluation

Evaluation functions are implemented in `src/road_safety/evaluation.py`.

The validation workflow is executed through `model_evaluation.py`.

The benchmark, GLM and LightGBM are compared using the same held-out validation sample.

### Evaluation metrics

| Metric | Purpose | Preferred direction |
|---|---|---|
| Log loss | Accuracy of predicted probabilities. | Lower |
| Mean deviance | Binomial predictive deviance. | Lower |
| Brier score | Mean squared probability prediction error. | Lower |
| ROC-AUC | Discrimination between positive and negative outcomes. | Higher |
| Normalised Gini | Ranking performance derived from ROC-AUC. | Higher |
| Mean prediction bias | Difference between mean predicted probability and observed outcome frequency. | Closer to zero |

Log loss is the primary evaluation metric because the prediction problem focuses on estimating probabilities rather than assigning observations to classes using an arbitrary classification threshold.

### Calibration

Calibration is assessed by comparing mean predicted probabilities with observed serious or fatal collision proportions across quantile-based prediction groups.

The predictive models are evaluated using up to ten groups. The constant-probability benchmark is represented by a single group.

Both full-range and focused calibration plots are generated.

The evaluation workflow saves numerical results to `results/` and calibration figures to `figures/`.

## Model interpretability

Reusable interpretability functions are implemented in `src/road_safety/interpretability.py`.

### Permutation feature importance

Permutation feature importance measures the deterioration in predictive performance when an original predictor is randomly permuted.

Importance is measured as the mean increase in validation log loss across ten independent permutations.

The standard deviation across permutations is retained as a measure of permutation variability.

Importance is calculated for the nine original predictors rather than their individual transformed representations. This supports direct comparison between the GLM and LightGBM despite their different preprocessing pipelines.

### Partial dependence

Partial dependence is used to investigate how average predicted serious or fatal collision probabilities vary with selected predictors.

The analysis considers the five most important predictors identified by LightGBM:

- Latitude.
- Longitude.
- Date.
- Speed limit.
- Second road classification.

Both models are evaluated using the same reference sample of 10,000 validation observations and common predictor grids.

The reference sample is selected reproducibly using random seed 42.

Predictor grids are constructed using the complete validation sample. Latitude and longitude are evaluated at 50 equally spaced values between their respective fifth and 95th percentiles. Collision dates are evaluated at every seventh distinct observed date, while speed limit and second road classification are evaluated at all observed values.

Comparative partial dependence figures illustrate similarities and differences between the fitted models.

Feature importance and partial dependence describe predictive model behaviour. They do not establish causal effects.

## Generated outputs

Fitted model artefacts are excluded from Git but included in the submitted project archive to enable reproduction of the post-training analysis without retraining.

The project stores numerical results and fitted model artefacts in `results/`, with visualisations stored in `figures/`.

Principal numerical outputs include:

| Output | Description |
|---|---|
| `baseline_cv_results.csv` | Benchmark cross-validation performance. |
| `glm_cv_results.csv` | GLM hyperparameter search results. |
| `lgbm_cv_results.csv` | LightGBM hyperparameter search results. |
| `glm_model.joblib` | Fitted GLM pipeline. |
| `lgbm_model.joblib` | Fitted LightGBM pipeline. |
| `validation_metrics.csv` | Comparative held-out validation metrics. |
| `calibration_results.csv` | Predicted and observed probabilities by calibration group. |
| `feature_importance.csv` | Comparative permutation feature importance. |
| `partial_dependence.csv` | Comparative partial dependence estimates. |
| `glm_feature_importance.csv` | GLM permutation feature importance. |
| `lightgbm_feature_importance.csv` | LightGBM permutation feature importance. |

## Project structure

```text
uk-road-safety-prediction/
│
├── data/                                       # Raw and prepared datasets
│   ├── raw/                                    # Original, unmodified DfT data
│   │   ├── collisions.csv                      # Collision-level records
│   │   ├── vehicles.csv                        # Vehicle-level records
│   │   ├── casualties.csv                      # Casualty-level records
│   │   └── data_guide.xlsx                     # Official DfT variable definitions
│   ├── prepared_data_guide.md                  # Documentation of prepared variables
│   └── prepared.parquet                        # Cleaned dataset used for modelling
│
├── figures/                                    # Generated analytical visualisations
│   ├── feature_importance.png                  # Comparison of permutation importance
│   ├── lgbm_hyperparameter_search.png          # Training and CV loss across configurations
│   ├── model_calibration_zoomed.png            # Calibration plot with restricted axes
│   ├── model_calibration.png                   # Full-range model calibration plot
│   ├── partial_dependence_date.png             # Partial dependence of collision date
│   ├── partial_dependence_latitude.png         # Partial dependence of latitude
│   ├── partial_dependence_longitude.png        # Partial dependence of longitude
│   ├── partial_dependence_second_road_class.png # Partial dependence of second road class
│   ├── partial_dependence_speed_limit.png      # Partial dependence of speed limit
│   ├── severity_by_speed_and_area.png          # Severity by speed limit and area type
│   └── severity_by_unknown_count.png           # Severity by number of encoded unknowns
│
├── notebooks/                                  # Interactive data analysis
│   └── eda_cleaning.ipynb                      # Exploratory analysis and data preparation
│
├── results/                                    # Fitted models and numerical results
│   ├── baseline_cv_results.csv                 # Benchmark cross-validation results
│   ├── calibration_results.csv                 # Predicted and observed severity rates
│   ├── feature_importance.csv                  # Combined permutation importance results
│   ├── glm_cv_results.csv                      # GLM hyperparameter search results
│   ├── glm_feature_importance.csv              # GLM permutation importance results
│   ├── glm_model.joblib                        # Optimal fitted GLM pipeline
│   ├── lgbm_cv_results.csv                     # LightGBM hyperparameter search results
│   ├── lgbm_model.joblib                       # Optimal fitted LightGBM pipeline
│   ├── lightgbm_feature_importance.csv         # LightGBM permutation importance results
│   ├── partial_dependence.csv                  # Partial dependence results for both models
│   └── validation_metrics.csv                  # Held-out predictive performance
│
├── src/                                        # Modular source code
│   └── road_safety/                            # Installable Python package
│       ├── __init__.py                         # Package initialisation
│       ├── data.py                             # Data downloading, loading and verification
│       ├── evaluation.py                       # Predictive performance and calibration metrics
│       ├── feature_engineering.py              # Feature transformations and custom encoder
│       ├── interpretability.py                 # Permutation importance and partial dependence
│       ├── modelling.py                        # Model construction, splitting and tuning
│       ├── plotting.py                         # Reusable visualisation functions
│       └── preprocessing.py                    # Data cleaning and predictor selection
│
├── tests/                                      # Automated unit tests
│   ├── __init__.py                             # Test package initialisation
│   ├── test_data.py                            # Tests for data loading and verification
│   ├── test_evaluation.py                      # Tests for evaluation and calibration
│   ├── test_feature_engineering.py             # Tests for transformations and custom encoder
│   ├── test_interpretability.py                # Tests for model interpretation functions
│   ├── test_modelling.py                       # Tests for modelling and tuning functions
│   ├── test_plotting.py                        # Tests for visualisation functions
│   └── test_preprocessing.py                   # Tests for cleaning and target construction
│
├── .gitattributes                              # Git file handling configuration
├── .gitignore                                  # Files excluded from Git version control
├── .pre-commit-config.yaml                     # Automated linting and type checking
├── model_evaluation.py                         # Held-out model evaluation and calibration
├── model_interpretability.py                   # Calculation of permutation feature importance
├── model_partial_dependence.py                 # Calculation of partial dependence
├── model_training.py                           # Model training and hyperparameter optimisation
├── pixi.lock                                   # Locked dependencies for reproducibility
├── pixi.toml                                   # Environment dependencies and executable tasks
├── plot_interpretability.py                    # Generation of model interpretation figures
├── plot_model_selection.py                     # Visualisation of hyperparameter search results
├── pyproject.toml                              # Python package configuration
└── README.md                                   # Project documentation and execution instructions
```

## Software environment

The project uses Python 3.13 and the following principal libraries:

- NumPy
- pandas
- PyArrow
- SciPy
- Matplotlib
- Seaborn
- scikit-learn
- LightGBM
- Joblib
- pytest

Dependencies are managed through `pixi.toml` and `pixi.lock`.

The project is configured as an installable Python package using `pyproject.toml` and is installed in editable mode through Pixi.

Project-relative paths are used to avoid dependencies on machine-specific absolute file locations.

## Testing

Unit tests are located in `tests/` and are implemented using pytest.

Tests cover the following components:

| Component | Principal areas of coverage |
|---|---|
| Data loading | File handling, identifier preservation, checksum verification and download behaviour. |
| Data preprocessing | Schema validation, target construction, invalid observations, categorical codes and input immutability. |
| Feature engineering | Temporal transformations, interaction features, cyclical encoding and preprocessing pipelines. |
| Modelling | Reproducible splitting, model construction and modelling workflow behaviour. |
| Evaluation | Predictive metrics, probability validation and calibration calculations. |
| Interpretability | Permutation importance, partial dependence, predictor grids and interpretation plotting. |

Synthetic datasets, temporary files and simulated network responses are used to support isolated testing without requiring the original raw datasets or live network requests.

Parametrised tests are used where appropriate to investigate multiple input configurations and edge cases.

Run the complete test suite using:

```bash
pixi run test
```

## Code quality and pre-commit hooks

The project uses automated code quality checks to maintain consistent coding standards and improve reliability.

- **Flake8:** checks Python formatting and common programming errors.
- **mypy:** performs static type checking.
- **pytest:** tests the functional behaviour of the implementation.

### Installing pre-commit hooks

Within a Git working repository, install the pre-commit hooks using:

```bash
pixi run pre-commit install
```

### Running code quality checks

The pre-commit workflow requires a Git working repository. Environment installation, unit testing and analytical workflows do not require Git metadata.

To run the configured hooks across all tracked files:

```bash
pixi run lint
```

Flake8 and mypy are automatically executed before relevant Git commits once the hooks have been installed.

The hook versions are pinned in `.pre-commit-config.yaml` to support reproducibility.

Unit tests are executed separately using the Pixi test task.

## Computational requirements

The dataset contains more than 500,000 collision observations.

The GLM and LightGBM hyperparameter searches are computationally intensive because each candidate specification is evaluated across five cross-validation folds.

The complete training workflow may require several hours, depending on hardware, solver convergence and available computational resources.

Evaluation and interpretation are substantially less computationally expensive than model training.

The project was developed on an Apple Silicon MacBook with 16 GB of RAM.

The Pixi workspace is configured for macOS, Linux and Windows platforms. However, exact numerical results and execution times may vary across operating systems, hardware architectures and numerical library implementations.

## Independent reproducibility audit

An independent reproducibility audit was conducted using a separate copy of the project on macOS (Apple Silicon). The existing Python environment, prepared dataset and downstream analytical outputs were excluded from the audit copy.

The environment was reconstructed using `pixi install --locked`, and the documented execution workflow was followed without modifying the source code.

| Verification | Result |
|---|---|
| Locked environment reconstruction | Successful |
| Editable package installation and module imports | Successful |
| Unit tests | 392 passed, no failures or warnings |
| Raw dataset integrity and loading | All three datasets passed SHA-256 verification and matched expected dimensions |
| EDA notebook execution | Successful |
| Prepared dataset reproduction | Exact DataFrame equality across 513,745 observations and 11 variables |
| Post-training analytical workflow | Successful |
| Numerical output reproduction | All six regenerated CSV datasets matched the original results exactly |
| Figure regeneration | All 11 expected figures generated, with no missing or additional files |

Exact numerical equality was verified using `pandas.testing.assert_frame_equal` with `check_exact=True`.

The audit retained the original fitted model artefacts and cross-validation results to avoid repeating computationally expensive hyperparameter searches. Consequently, it verifies independent environment reconstruction, data preparation and post-training analytical reproducibility, rather than independent model estimation.

Figure reproduction was verified by comparing the generated filenames and file counts, rather than pixel-level equality. Execution on other configured operating systems was not independently tested.

Fresh downloads from the DfT website were not independently tested during the audit.

## Limitations

The analysis is subject to several limitations:

- The dataset contains recorded personal injury collisions rather than all collisions or all road journeys.
- Predictions are conditional on a recorded collision occurring and do not estimate unconditional collision risk.
- Reporting practices, recording systems and severity classifications may vary across police forces and over time.
- Excluded predictors and unobserved factors may contain additional information relevant to collision severity.
- Exploratory analysis was conducted before the training and validation split, so the validation sample was not completely isolated from exploratory feature selection decisions.
- Random validation assesses predictive performance within the observed period rather than future-period or geographically independent generalisation.
- Permutation feature importance can be affected by correlated predictors.
- Partial dependence can evaluate predictor combinations that are uncommon or unrealistic in the observed data.
- Predictive relationships should not be interpreted as causal estimates of road safety interventions.

These limitations should be considered when interpreting the model results and their potential implications for road safety policy.

## Data attribution

Source: Department for Transport, Road Safety Open Data, STATS19 collision, vehicle and casualty records, 2021–2025.

Official data source:

https://www.gov.uk/government/statistical-data-sets/road-safety-open-data

The original data and accompanying documentation remain attributable to the Department for Transport and are subject to the applicable government data licensing terms.

## AI use statement

Generative AI tools were used during the development of this project in the following ways:

- Copilot in Visual Studio Code was used to explain and assist in resolving Flake8 and mypy errors.
- OpenAI's GPT-6.2 was used to assist with the development of Python functions and corresponding unit tests, particularly the implementation of SHA-256 checksum verification and its associated tests. It also assisted with the formatting of this README markdown file.
- GPT-6.2 was also used to combine the individual partial dependence plots into Figure 8 of the report. The underlying plots can be reproduced independently using the project's plotting scripts.
