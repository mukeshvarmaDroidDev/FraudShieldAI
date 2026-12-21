from pathlib import Path
from typing import Union
import pandas as pd

PathLike = Union[str, Path]

def load_transactions(path: PathLike) -> pd.DataFrame:
    """Load transaction records from a CSV file without mutating or dropping rows.

    Parameters
    ----------
    path : str or Path
        Path to the transaction CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded transaction data preserving all original rows, columns, and values.

    Raises
    ------
    ValueError
        If ``path`` is empty or points to a directory or unsupported file type.
    FileNotFoundError
        If ``path`` does not exist on disk.
    pd.errors.EmptyDataError
        If the CSV file contains no columns or data.
    pd.errors.ParserError
        If the CSV file is malformed and cannot be parsed.
    OSError
        If the file cannot be read due to permissions or I/O issues.
    """
    if path is None or str(path).strip() == "":
        raise ValueError("Transaction dataset path must be a non-empty string or Path.")

    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"Transaction dataset not found at: {file_path}")

    if file_path.is_dir():
        raise ValueError(f"Expected a file path, got a directory: {file_path}")

    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            f"Unsupported dataset format '{file_path.suffix}' for {file_path}. Expected a .csv file."
        )

    try:
        data = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise pd.errors.EmptyDataError(f"Transaction CSV file is empty: {file_path}") from exc
    except pd.errors.ParserError as exc:
        raise pd.errors.ParserError(f"Failed to parse transaction CSV file: {file_path}") from exc
    except OSError as exc:
        raise OSError(f"Unable to read transaction dataset at {file_path}: {exc}") from exc

    return data.copy()
