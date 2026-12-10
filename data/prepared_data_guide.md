# Prepared Dataset — Data Dictionary

## 1. Dataset overview

The prepared dataset is derived from the Department for Transport's STATS19 road safety collision data covering Great Britain between 2021 and 2025.

- **Source:** https://www.gov.uk/government/statistical-data-sets/road-safety-open-data
- **File:** `prepared.parquet`
- **Format:** Apache Parquet
- **Observations:** 513,745
- **Variables:** 11
- **Unit of observation:** Individual recorded personal injury collision
- **Primary identifier:** `collision_index`
- **Prediction target:** `serious_or_fatal`

The dataset contains nine raw predictors, one unique identifier and one derived binary target.

## 2. Variable definitions

| Variable | Data type | Description |
|---|---|---|
| `collision_index` | string | Unique collision identifier combining the collision year and collision reference number. |
| `date` | datetime64[us] | Calendar date of the collision. |
| `time` | timedelta64[us] | Recorded collision time represented as elapsed time since midnight. |
| `latitude` | float64 | Geographical latitude in decimal degrees. |
| `longitude` | float64 | Geographical longitude in decimal degrees. |
| `speed_limit` | int64 | Recorded speed limit in miles per hour. |
| `first_road_class` | int64 | Categorical classification of the first road. |
| `second_road_class` | int64 | Categorical classification of the second road, where applicable. |
| `light_conditions` | int64 | Recorded lighting conditions at the collision location. |
| `urban_or_rural_area` | int64 | Urban or rural classification of the collision location. |
| `serious_or_fatal` | int64 | Binary indicator of whether the collision was serious or fatal. |

## 3. Categorical code definitions

The following category definitions are based on the official DfT 2025 road safety open dataset data guide, specifically the `2024_code_list` worksheet.

### 3.1 First road class

| Code | Description |
|---:|---|
| -1 | Data missing or out of range |
| 1 | Motorway |
| 2 | A(M) |
| 3 | A |
| 4 | B |
| 5 | C |
| 6 | Unclassified |

### 3.2 Second road class

| Code | Description |
|---:|---|
| -1 | Data missing or out of range |
| 0 | Not at junction or within 20 metres |
| 1 | Motorway |
| 2 | A(M) |
| 3 | A |
| 4 | B |
| 5 | C |
| 6 | Unclassified |
| 9 | Unknown (self rep only) |

### 3.3 Light conditions

| Code | Description |
|---:|---|
| -1 | Data missing or out of range |
| 1 | Daylight |
| 4 | Darkness - lights lit |
| 5 | Darkness - lights unlit |
| 6 | Darkness - no lighting |
| 7 | Darkness - lighting unknown |

### 3.4 Urban or rural area

| Code | Description |
|---:|---|
| -1 | Data missing or out of range |
| 1 | Urban |
| 2 | Rural |
| 3 | Unallocated |

### 3.5 Speed limit

The permitted speed limits retained in the prepared dataset are 20, 30, 40, 50, 60 and 70 mph.

The original DfT specification also defines:

| Code | Description |
|---:|---|
| -1 | Data missing or out of range |
| 99 | Unknown (self reported) |

Neither of these codes is retained in the prepared dataset.

## 4. Derived target variable

The binary target `serious_or_fatal` is constructed from the original `collision_severity` variable.

| Original code | Original severity | Binary target |
|---:|---|---:|
| 1 | Fatal | 1 |
| 2 | Serious | 1 |
| 3 | Slight | 0 |

The original severity variable is removed following target construction.

### Target distribution

| Target | Observations | Proportion |
|---|---:|---:|
| 0 — Slight | 389,397 | 75.80% |
| 1 — Serious or fatal | 124,348 | 24.20% |
| Total | 513,745 | 100.00% |

## 5. Data cleaning and validation

The prepared dataset was generated using the following procedures:

- Selection of nine raw predictors following exploratory data analysis.
- Validation of required columns and unique collision identifiers.
- Removal of three observations with invalid speed limits.
- Removal of 53 observations with missing geographical coordinates.
- Validation of geographical coordinate ranges.
- Conversion of date and time variables into temporal data types.
- Validation and preservation of recognised categorical codes.
- Construction of the binary target.
- Removal of the original severity variable and excluded predictors.
- Resetting of the DataFrame index.

A total of 56 observations were removed, retaining approximately 99.989% of the original collision dataset.

## 6. Missing and unknown values

The prepared dataset contains no explicit null values.

However, recognised categorical codes representing missing, unknown, unallocated or structurally distinct observations have been preserved.

These codes must not be interpreted as continuous numerical quantities. In particular, `-1` does not represent a negative measurement, and `0` in `second_road_class` represents a distinct structural category rather than missing information.

## 7. Reproducibility

The prepared dataset can be regenerated from the original collision data using the functions in `src/road_safety/preprocessing.py`:

- `clean_data()`
- `save_prepared_data()`

The cleaning decisions and exploratory investigations are documented in `notebooks/eda_cleaning.ipynb`.

The preprocessing implementation is tested in `tests/test_preprocessing.py`.

Parquet round-trip validation was performed to confirm that saving and reloading the dataset preserves its values, schema and data types.

## 8. Intended use and limitations

The dataset is intended for predicting collision severity conditional on a recorded personal injury collision.

It is not designed to estimate the unconditional probability of a collision occurring or to identify causal effects of road characteristics.

Differences in reporting practices, administrative missingness and changes in recording standards may affect model generalisability. The retained predictors are not guaranteed to be entirely free from reporting-related information.

Feature engineering and model-specific transformations are performed separately within the modelling workflow.

## 9. References

Department for Transport. Road safety open data.

https://www.gov.uk/government/statistical-data-sets/road-safety-open-data

Department for Transport. Road safety open dataset data guide, 2025 edition, `2024_code_list` worksheet.
