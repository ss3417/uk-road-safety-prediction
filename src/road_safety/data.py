"""Functions for acquiring and loading raw road safety data."""

import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen
import pandas as pd


# Define project-relative paths independently of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Map dataset names to their corresponding raw CSV files.
DATA_FILES = {
    "collisions": "collisions.csv",
    "vehicles": "vehicles.csv",
    "casualties": "casualties.csv",
}

# Official Department for Transport download directory.
BASE_URL = (
    "https://data.dft.gov.uk/road-accidents-safety-data/"
)

# Map dataset names to their official download URLs.
DATA_URLS = {
    "collisions": (
        BASE_URL
        + "dft-road-casualty-statistics-collision-last-5-years.csv"
    ),
    "vehicles": (
        BASE_URL
        + "dft-road-casualty-statistics-vehicle-last-5-years.csv"
    ),
    "casualties": (
        BASE_URL
        + "dft-road-casualty-statistics-casualty-last-5-years.csv"
    ),
}

# SHA-256 checksums of the original 2021–2025 datasets.
# Used to detect changes to the original raw data files.
DATA_CHECKSUMS = {
    "collisions": (
        "06a03c0e5504175e23ed98e3e0b4767ac"
        "61d396c073405a1bddab9339c18f948"
    ),
    "vehicles": (
        "b0083814281551edc26f25ea78c27b626"
        "4ebca9acd3167685b539fa94dcf93ab"
    ),
    "casualties": (
        "870be5a934ae10baf5c52163d59eccba"
        "0ab2f40327ffa6b2bd354d2e7ee6b108"
    ),
}


def verify_checksum(
    file_path: Path,
    expected_checksum: str,
) -> None:
    """Verify the SHA-256 checksum of a file.

    Parameters
    ----------
    file_path : Path
        Path to the file being verified.
    expected_checksum : str
        Expected SHA-256 hexadecimal checksum.

    Raises
    ------
    ValueError
        If the calculated checksum differs from the expected
        checksum.
    OSError
        If the file cannot be opened or read.
    """
    # Calculate the checksum of the file.
    with file_path.open("rb") as file:
        actual_checksum = hashlib.file_digest(
            file, "sha256"
        ).hexdigest()

    # Reject files that differ from the original dataset.
    if actual_checksum != expected_checksum:
        raise ValueError(
            f"Checksum mismatch for {file_path.name}. "
            "The file differs from the original dataset. "
            "See the README for data acquisition instructions."
        )


def download_data(
    data_dir: Path = RAW_DATA_DIR,
    overwrite: bool = False,
) -> None:
    """Download raw road safety datasets from the DfT.

    Parameters
    ----------
    data_dir : Path, optional
        Directory in which the downloaded CSV files are stored.
        Defaults to the project's data/raw directory.
    overwrite : bool, optional
        Whether to replace existing files. Defaults to False.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If a dataset fails SHA-256 checksum verification.
    OSError
        If a file cannot be downloaded or written successfully.

    Notes
    -----
    Existing files are preserved unless overwrite is True.
    Downloads are initially written to temporary files to prevent
    incomplete downloads from being treated as valid datasets.

    The source URLs provide a rolling five-year dataset and may
    change when new data are published.
    """
    data_dir = Path(data_dir)

    # Create the raw data directory if it does not exist.
    data_dir.mkdir(parents=True, exist_ok=True)

    for name, filename in DATA_FILES.items():
        file_path = data_dir / filename

        # Avoid downloading files that already exist.
        if file_path.is_file() and not overwrite:
            verify_checksum(file_path, DATA_CHECKSUMS[name])
            print(f"Skipping {filename}: file already exists.")
            continue

        # Use a temporary file to protect against partial downloads.
        temp_path = file_path.with_suffix(".csv.part")

        print(f"Downloading {filename}...")

        try:
            with urlopen(DATA_URLS[name], timeout=60) as response:
                with temp_path.open("wb") as output_file:
                    shutil.copyfileobj(response, output_file)

            # Verify the downloaded file before saving it.
            verify_checksum(temp_path, DATA_CHECKSUMS[name])
            # Replace the destination only after a successful download.
            temp_path.replace(file_path)

        except (OSError, ValueError):
            # Remove incomplete or invalid downloads.
            temp_path.unlink(missing_ok=True)
            raise

        print(f"Successfully downloaded {filename}.")


def load_data(
    data_dir: Path = RAW_DATA_DIR,
) -> dict[str, pd.DataFrame]:
    """Load the raw road safety datasets.

    Parameters
    ----------
    data_dir : Path, optional
        Directory containing the raw collision, vehicle and casualty
        CSV files. Defaults to the project's data/raw directory.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary containing the three raw datasets, with keys
        'collisions', 'vehicles' and 'casualties'.

    Raises
    ------
    ValueError
        If a dataset fails SHA-256 checksum verification.
    FileNotFoundError
        If any of the required CSV files are missing.

    Notes
    -----
    Collision identifiers and reference numbers are loaded as strings
    to preserve their original formatting and leading zeros.

    No data cleaning, merging or feature engineering is performed.
    """
    data_dir = Path(data_dir)

    # Check that all required files exist before loading any data.
    for name, filename in DATA_FILES.items():
        file_path = data_dir / filename

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required data file not found: {file_path}. "
                "See the README for data acquisition instructions."
            )

        # Verify that the raw dataset has not changed.
        verify_checksum(file_path, DATA_CHECKSUMS[name])

    # Preserve identifier formatting across all three datasets.
    identifier_dtypes = {
        "collision_index": "string",
        "collision_ref_no": "string",
    }

    # Load each raw dataset without modifying its contents.
    datasets = {
        name: pd.read_csv(
            data_dir / filename,
            dtype=identifier_dtypes,
            low_memory=False,
        )
        for name, filename in DATA_FILES.items()
    }

    return datasets
