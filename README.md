# UK Road Safety: Predicting Collision Severity

## Project overview

This project investigates whether road, environmental, temporal
and vehicle characteristics can predict the severity of
police-reported road collisions in Great Britain.

The analysis uses publicly available STATS19 road safety data
published by the UK Department for Transport (DfT), covering
the period 2021–2025.

## Research question

To what extent can road, environmental, temporal and vehicle
characteristics predict whether a police-reported road
collision results in serious or fatal injuries in Great Britain?

The prediction problem is formulated as a binary
classification task:

- 0: Slight collision.
- 1: Serious or fatal collision.

The project aims to compare the predictive performance and
interpretability of a Generalised Linear Model (GLM) and a
Light Gradient Boosting Machine (LightGBM).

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

### 4. Exploratory data analysis

Open `notebooks/eda_cleaning.ipynb` in VS Code.

Select the Python interpreter associated with the project's
Pixi environment as the Jupyter kernel.

Run the notebook cells sequentially.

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

The intended unit of analysis is an individual collision.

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

## Project structure

```text
uk-road-safety-prediction/
├── data/
│   └── raw/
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

Unit tests are located in the `tests/` directory and are
implemented using pytest.

The data module tests cover:

- Successful loading of raw datasets.
- Preservation of identifier formatting.
- Missing file handling.
- Detection of modified datasets.
- SHA-256 checksum verification.
- Successful and unsuccessful downloads.
- Preservation of existing files.
- Removal of incomplete or invalid downloads.

Synthetic datasets and simulated network responses are used
to ensure that the data module tests are independent of the
original datasets and internet availability.

Run the test suite using:

```bash
pixi run test

## Code Quality and Pre-commit Hooks

This project uses automated code quality checks to maintain
consistent coding standards and improve reliability.

- Flake8: checks Python formatting and common programming errors.
- mypy: performs static type checking.
- pytest: verifies the functional correctness of the code.

To install the Git pre-commit hooks:

```bash
pixi run pre-commit install
```

To run the configured hooks across all tracked files:

```bash
pixi run pre-commit run --all-files
```

To execute the unit test suite (can be done since pytest is saved as test in pixi.toml):

```bash
pixi run test
```

Flake8 and mypy are automatically executed before each relevant
Git commit. If either check fails, the commit is blocked until
the identified issues are resolved.

The hook versions are pinned in `.pre-commit-config.yaml`
to support reproducibility.
