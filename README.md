# UK Road Safety: Predicting Collision Severity

## Project overview

This project investigates whether observable road, environmental and temporal characteristics can predict the severity of recorded personal injury collisions in Great Britain.

The analysis uses publicly available STATS19 road safety data published by the UK Department for Transport (DfT), covering the period 2021–2025.

## Research question

To what extent can observable road, environmental and temporal characteristics predict the severity of road collisions in Great Britain, and what insights can these predictions provide for road safety policy?

The prediction problem is formulated as a binary classification task:

- 0: Slight collision.
- 1: Serious or fatal collision.

The project aims to compare the predictive performance and interpretability of a Generalised Linear Model (GLM) and a Light Gradient Boosting Machine (LightGBM).

The analysis is conditional on a recorded personal injury collision occurring. It does not estimate the unconditional probability of a collision or establish causal relationships between predictors and collision severity.

## Getting started

### 1. Environment setup

The project uses Pixi for dependency and environment management.

Install Pixi by following the instructions at:

https://pixi.sh/

From the root directory of the repository, run:

```bash
pixi install
```

This installs the required dependencies and the project's
Python package in editable mode.

The `pixi.lock` file records the resolved environment
dependencies to support reproducibility.

### 2. Download the raw data

Run the following command from the repository root:

```bash
pixi run python -c "from road_safety.data import download_data; download_data()"
```

This downloads the required datasets into `data/raw/` and
verifies their SHA-256 checksums.

Existing valid files are preserved by default.

### 3. Run the unit tests

```bash
pixi run test
```

### 4. Exploratory data analysis and data preparation

Open `notebooks/eda_cleaning.ipynb` in VS Code.

Select the Python interpreter associated with the project's Pixi environment as the Jupyter kernel.

Restart the kernel and run all notebook cells sequentially.

This reproduces the exploratory analysis, applies the data cleaning procedures and generates `data/prepared.parquet`.

The prepared dataset is validated by comparing the cleaned DataFrame with the reloaded Parquet file.

## Data

### Data source

Department for Transport (DfT), Road Safety Open Data:

https://www.gov.uk/government/statistical-data-sets/road-safety-open-data

The project uses three related datasets covering 2021–2025.

| Dataset | Observations | Variables |
|---------|-------------:|----------:|
| Collisions | 513,801 | 44 |
| Vehicles | 937,265 | 32 |
| Casualties | 652,821 | 24 |

The collision dataset contains collision-level information,
including severity, location, road characteristics and
environmental conditions.

The vehicle dataset contains information about vehicles and
drivers involved in each collision.

The casualty dataset contains information about individuals
injured or killed in each collision.

The datasets are linked through the `collision_index`
identifier.

The unit of analysis is an individual collision.

All three datasets were acquired and investigated during the initial exploratory analysis. Following iterative refinement of the research question, the final prediction problem uses only collision-level predictors.

Vehicle and casualty characteristics are excluded from the prepared modelling dataset to maintain the focus on observable road, environmental and temporal characteristics and reduce the risk of incorporating information arising from the collision itself.

### Manual data acquisition

Alternatively, download the three datasets from the
"Latest 5 years of data" section of the DfT website.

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
    └── casualties.csv
```

The original CSV files are excluded from Git due to their size.

The accompanying DfT data guide provides definitions and
coding conventions for the variables.

### Data loading

The raw datasets are loaded using the `load_data()` function
defined in `src/road_safety/data.py`.

```python
from road_safety.data import load_data

datasets = load_data()

collisions = datasets["collisions"]
vehicles = datasets["vehicles"]
casualties = datasets["casualties"]
```

Collision identifiers and reference numbers are explicitly
loaded as strings to preserve their original formatting,
including leading zeros.

The loading function does not perform data cleaning, merging
or feature engineering.

### Data integrity and versioning

SHA-256 checksums of the original datasets are recorded in
`src/road_safety/data.py`.

Checksums are verified during both data acquisition and
loading to prevent modified or incomplete datasets from being
used silently.

The DfT provides rolling five-year datasets. Consequently,
the contents of the source files may change following future
releases or historical revisions.

Exact reproduction requires the original 2021–2025 dataset
snapshot. Checksum verification detects changes but does not
recover previous dataset versions.

## Exploratory Data Analysis and Data Preparation

Exploratory data analysis is conducted in `notebooks/eda_cleaning.ipynb`.

The notebook documents the iterative development of the prediction problem, including:

- Initial data exploration and relational integrity checks.
- Investigation of missing values, duplicate observations and invalid measurements.
- Analysis of the target distribution and class imbalance.
- Temporal, geographical, univariate and multivariate analysis.
- Investigation of reporting-related information and potential target leakage.
- Feature selection and justification of data cleaning decisions.

### Reproducing the prepared dataset

1. Install the project environment using Pixi.
2. Obtain the original datasets following the data acquisition instructions above.
3. Open `notebooks/eda_cleaning.ipynb`.
4. Select the Python kernel associated with the project's Pixi environment.
5. Restart the kernel and run all cells sequentially.

The notebook generates `data/prepared.parquet` using the reusable cleaning and saving functions implemented in `src/road_safety/preprocessing.py`.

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
| Positive class proportion | 24.20% |
| Explicit missing values | 0 |
| File format | Apache Parquet |

Recognised categorical codes representing missing, unknown or structurally distinct observations are preserved.

The prepared dataset contains the cleaned predictors before model-specific feature engineering. Feature transformations are performed separately within the modelling workflow.

A complete description of the prepared variables, categorical codes, cleaning decisions and dataset limitations is provided in [`data/prepared_data_guide.md`](data/prepared_data_guide.md).

### Data validation

The preprocessing implementation validates the required schema, collision identifiers, geographical coordinates, severity codes, temporal values and categorical codes.

Parquet round-trip validation confirms that saving and reloading the prepared dataset preserves its values, schema and data types.

## Project structure

```text
uk-road-safety-prediction/
├── data/
│   ├── raw/
│   ├── prepared.parquet
│   └── prepared_data_guide.md
├── figures/
├── notebooks/
│   └── eda_cleaning.ipynb
├── results/
├── src/
│   └── road_safety/
│       ├── __init__.py
│       ├── data.py
│       ├── preprocessing.py
│       ├── plotting.py
│       ├── feature_engineering.py
│       ├── modelling.py
│       └── evaluation.py
├── tests/
│   ├── __init__.py
│   ├── test_data.py
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   └── test_modelling.py
├── model_training.py
├── pixi.toml
├── pixi.lock
├── pyproject.toml
├── .pre-commit-config.yaml
├── .gitattributes
├── .gitignore
└── README.md
```

## Software environment

The project uses Python 3.13 and the following principal
libraries:

- NumPy
- pandas
- PyArrow
- SciPy
- Matplotlib
- Seaborn
- scikit-learn
- LightGBM
- pytest

Dependencies are managed through `pixi.toml` and `pixi.lock`.

The project is configured as an installable Python package
using `pyproject.toml`.

## Testing

Unit tests are located in the `tests/` directory and are implemented using pytest.

The test suite currently contains 60 passing test cases.

| Module | Test cases |
|---|---:|
| Data loading | 15 |
| Data preprocessing | 45 |
| Total | 60 |

### Data loading tests

The data module tests cover:

- Successful loading of raw datasets.
- Preservation of identifier formatting.
- Missing file handling.
- Detection of modified datasets.
- SHA-256 checksum verification.
- Successful and unsuccessful downloads.
- Preservation of existing files.
- Removal of incomplete or invalid downloads.

### Data preprocessing tests

The preprocessing module tests cover:

- Required columns and output schema.
- Binary target construction.
- Filtering of invalid observations.
- Validation of geographical coordinates.
- Validation of collision severity codes.
- Temporal conversion and validation.
- Validation and preservation of recognised categorical codes.
- Missing and duplicate collision identifiers.
- Preservation of identifier formatting.
- Input DataFrame immutability.

Synthetic datasets, temporary files and simulated network responses are used to ensure that the test suite is independent of the original datasets and internet availability.

Run the complete test suite using:

```bash
pixi run test
```

## Code Quality and Pre-commit Hooks

This project uses automated code quality checks to maintain consistent coding standards and improve reliability.

- **Flake8:** checks Python formatting and common programming errors.
- **mypy:** performs static type checking.
- **pytest:** tests the functional behaviour of the implementation.

The codebase uses modular functions, type annotations and docstrings to improve readability, maintainability and reproducibility.

### Installing pre-commit hooks

To install the Git pre-commit hooks:

```bash
pixi run pre-commit install
```

### Running code quality checks

To run the configured hooks across all tracked files:

```bash
pixi run pre-commit run --all-files
```

Flake8 and mypy are automatically executed before each relevant Git commit once the hooks have been installed. If either check fails, the commit is blocked until the identified issues are resolved.

The hook versions are pinned in `.pre-commit-config.yaml` to support reproducibility.

Unit tests are executed separately using the Pixi test task described in the Testing section.

## AI use statement 

Throughout the project AI was used in several ways:
- Copilot in VS code (GPT Luna) to explain flake8 and mypy errors that were raised
- OpenAI's GPT-6.2 was used for syntax explanation, similar to StackOverflow
