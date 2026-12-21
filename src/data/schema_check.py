"""Record dataset provenance and SHA-256 checksums without committing raw data."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd

PathLike = Union[str, Path]


@dataclass
class DatasetProvenance:
    """Metadata gate for verifying a dataset before training or evaluation."""

    file_name: str
    sha256: str
    row_count: int
    column_count: int
    columns: List[str]
    source: str = "unverified"
    version: str = "unknown"
    license_terms: str = "unverified"
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "file_name": self.file_name,
            "sha256": self.sha256,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "columns": self.columns,
            "source": self.source,
            "version": self.version,
            "license_terms": self.license_terms,
            "notes": self.notes,
        }


def compute_sha256(path: PathLike, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file in chunks."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    if file_path.is_dir():
        raise ValueError(f"Expected a file path, got a directory: {file_path}")

    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def build_provenance_record(
    path: PathLike,
    data: pd.DataFrame,
    source: str = "unverified",
    version: str = "unknown",
    license_terms: str = "unverified",
    notes: Optional[str] = None,
) -> DatasetProvenance:
    """Build a non-sensitive provenance record from a loaded DataFrame and file path."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected 'data' to be a pandas DataFrame.")

    file_path = Path(path)
    return DatasetProvenance(
        file_name=file_path.name,
        sha256=compute_sha256(file_path),
        row_count=int(len(data)),
        column_count=int(data.shape[1]),
        columns=[str(col) for col in data.columns],
        source=source,
        version=version,
        license_terms=license_terms,
        notes=notes,
    )


def save_provenance_json(record: DatasetProvenance, output_path: PathLike) -> Path:
    """Write provenance metadata JSON (safe to share; excludes raw transaction rows)."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
    return target