"""Unit tests for raw data acquisition and loading."""

import hashlib
import io
from pathlib import Path

import pandas as pd
import pytest

from road_safety import data

@pytest.fixture
def sample_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Create synthetic raw datasets for unit testing."""

    checksums = {}

    for name, filename in data.DATA_FILES.items():
        # Create a small synthetic dataset.
        df = pd.DataFrame({
            "collision_index": ["001", "002", "003"],
            "collision_ref_no": ["0001", "0002", "0003"],
            "example_value": [10, 20, 30],
        })

        # Save the synthetic dataset to a temporary directory.
        file_path = tmp_path / filename
        df.to_csv(file_path, index=False)

        # Calculate the checksum of the synthetic file.
        with file_path.open("rb") as file:
            checksums[name] = hashlib.file_digest(
                file, "sha256"
            ).hexdigest()

    # Temporarily replace the original dataset checksums.
    monkeypatch.setattr(data, "DATA_CHECKSUMS", checksums)

    return tmp_path

def test_load_data(sample_data: Path) -> None:
    """Test that all three raw datasets are loaded correctly."""
    datasets = data.load_data(sample_data)

    assert set(datasets) == set(data.DATA_FILES)

    for df in datasets.values():
        assert isinstance(df, pd.DataFrame)
        assert df.shape == (3, 3)
        assert df["example_value"].tolist() == [10, 20, 30]

def test_load_data_preserves_identifiers(
    sample_data: Path,
) -> None:
    """Test that identifiers retain their original formatting."""
    datasets = data.load_data(sample_data)

    for df in datasets.values():
        assert pd.api.types.is_string_dtype(df["collision_index"])
        assert pd.api.types.is_string_dtype(df["collision_ref_no"])

        assert df["collision_index"].tolist() == [
            "001", "002", "003"
        ]
        assert df["collision_ref_no"].tolist() == [
            "0001", "0002", "0003"
        ]

@pytest.mark.parametrize("filename", list(data.DATA_FILES.values()))
def test_load_data_missing_file(
    sample_data: Path,
    filename: str,
) -> None:
    """Test that missing raw files raise an appropriate error."""
    (sample_data / filename).unlink()

    with pytest.raises(FileNotFoundError, match=filename):
        data.load_data(sample_data)

@pytest.mark.parametrize("filename", list(data.DATA_FILES.values()))
def test_load_data_modified_file(
    sample_data: Path,
    filename: str,
) -> None:
    """Test that modified datasets fail checksum verification."""
    file_path = sample_data / filename

    # Modify the original synthetic dataset.
    with file_path.open("a") as file:
        file.write("004,0004,40\n")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        data.load_data(sample_data)

def test_verify_checksum_valid(tmp_path: Path) -> None:
    """Test that a valid checksum is accepted."""
    file_path = tmp_path / "example.csv"
    content = b"value\n10\n20\n"

    file_path.write_bytes(content)

    expected_checksum = hashlib.sha256(content).hexdigest()

    assert data.verify_checksum(
        file_path, expected_checksum
    ) is None

def test_verify_checksum_invalid(tmp_path: Path) -> None:
    """Test that an invalid checksum raises ValueError."""
    file_path = tmp_path / "example.csv"
    file_path.write_bytes(b"value\n10\n20\n")

    # Generate a checksum for different file contents.
    expected_checksum = hashlib.sha256(
        b"different content"
    ).hexdigest()

    with pytest.raises(ValueError, match="Checksum mismatch"):
        data.verify_checksum(file_path, expected_checksum)

def test_download_data_skips_existing(
    sample_data: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that existing valid files are not downloaded again."""

    def unexpected_download(*args, **kwargs):
        pytest.fail("Existing files should not be downloaded.")

    monkeypatch.setattr(data, "urlopen", unexpected_download)

    data.download_data(sample_data)

def test_download_data_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that downloaded files are saved correctly."""
    content = b"value\n10\n20\n"
    checksum = hashlib.sha256(content).hexdigest()

    checksums = {
        name: checksum for name in data.DATA_FILES
    }

    monkeypatch.setattr(data, "DATA_CHECKSUMS", checksums)

    # Simulate a successful network response.
    monkeypatch.setattr(
        data,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(content),
    )

    data.download_data(tmp_path)

    for filename in data.DATA_FILES.values():
        assert (tmp_path / filename).read_bytes() == content

    assert not list(tmp_path.glob("*.part"))

def test_download_data_overwrite(
    sample_data: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that overwrite replaces existing files."""
    content = b"value\n40\n50\n"
    checksum = hashlib.sha256(content).hexdigest()

    monkeypatch.setattr(
        data,
        "DATA_CHECKSUMS",
        {name: checksum for name in data.DATA_FILES},
    )

    monkeypatch.setattr(
        data,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(content),
    )

    data.download_data(sample_data, overwrite=True)

    for filename in data.DATA_FILES.values():
        assert (sample_data / filename).read_bytes() == content

def test_download_data_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that interrupted downloads remove partial files."""

    def failed_copy(source, destination):
        destination.write(b"partial data")
        raise OSError("Simulated download failure")

    monkeypatch.setattr(
        data,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(b"example"),
    )

    monkeypatch.setattr(
        data.shutil, "copyfileobj", failed_copy
    )

    with pytest.raises(OSError):
        data.download_data(tmp_path)

    assert not list(tmp_path.iterdir())

def test_download_data_invalid_checksum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that invalid downloads are rejected and removed."""

    monkeypatch.setattr(
        data,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(b"invalid data"),
    )

    with pytest.raises(ValueError, match="Checksum mismatch"):
        data.download_data(tmp_path)

    assert not list(tmp_path.iterdir())

