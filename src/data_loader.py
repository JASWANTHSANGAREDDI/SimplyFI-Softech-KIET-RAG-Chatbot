"""Dataset loading and cleaning utilities for CSV and JSON files."""

from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import BinaryIO, Union

import pandas as pd


_NULL_STRINGS = {"", "nan", "none", "null", "n/a", "na", "nil", "-"}


@dataclass(frozen=True)
class DatasetStats:
    """Summary metrics produced during dataset loading and cleaning."""

    source_name: str
    raw_rows: int
    cleaned_rows: int
    dropped_empty_rows: int
    dropped_duplicate_rows: int
    columns: list[str]


@dataclass
class DatasetLoadResult:
    """Container for a cleaned DataFrame and its cleaning statistics."""

    df: pd.DataFrame
    stats: DatasetStats


def _normalize_cell(value: object) -> str:
    """Normalize a cell value to a clean string, returning '' for missing values."""
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    cleaned = " ".join(text.split())
    if cleaned.lower() in _NULL_STRINGS:
        return ""
    return cleaned


def _load_json_to_dataframe(raw_bytes: bytes) -> pd.DataFrame:
    """Parse JSON bytes into a flat Pandas DataFrame."""
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except UnicodeDecodeError:
        payload = json.loads(raw_bytes.decode("utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON file: {exc}") from exc

    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        # Support wrapped payloads such as {"records": [...]} or {"data": [...]}
        list_candidates = [v for v in payload.values() if isinstance(v, list)]
        if len(list_candidates) == 1 and all(isinstance(item, dict) for item in list_candidates[0]):
            records = list_candidates[0]
        else:
            records = [payload]
    else:
        raise ValueError("JSON dataset must be a list of objects or a JSON object.")

    if not records:
        raise ValueError("JSON dataset contains no records.")

    return pd.json_normalize(records)


def clean_dataframe(df: pd.DataFrame, source_name: str = "dataset") -> DatasetLoadResult:
    """Clean a DataFrame by normalizing text, removing empty/noise rows, and deduplicating."""
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    raw_rows = len(df)
    cleaned = df.copy()

    # Clean column names and drop completely unnamed/empty columns
    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    cleaned = cleaned.dropna(axis=1, how="all")
    if cleaned.columns.empty:
        raise ValueError("Dataset contains no usable columns.")

    # Normalize every cell to stripped string ('' represents missing/null)
    for col in cleaned.columns:
        cleaned[col] = cleaned[col].map(_normalize_cell)

    # Drop columns that became entirely empty after normalization
    non_empty_cols = [col for col in cleaned.columns if cleaned[col].astype(bool).any()]
    cleaned = cleaned[non_empty_cols]
    if cleaned.empty or cleaned.columns.empty:
        raise ValueError("Dataset contains no meaningful text values.")

    # Drop rows where all columns are empty
    has_any_text = cleaned.apply(lambda row: any(bool(val) for val in row), axis=1)
    cleaned = cleaned[has_any_text]

    # If the dataset follows an FAQ schema, require meaningful Question and Answer values
    col_lookup = {col.lower(): col for col in cleaned.columns}
    if "question" in col_lookup and "answer" in col_lookup:
        q_col = col_lookup["question"]
        a_col = col_lookup["answer"]
        cleaned = cleaned[
            (cleaned[q_col].str.len() >= 3) & (cleaned[a_col].str.len() >= 2)
        ]

    # Drop rows whose combined textual content is too short to be meaningful
    combined_len = cleaned.apply(lambda row: len(" ".join(v for v in row if v)), axis=1)
    cleaned = cleaned[combined_len >= 6]

    after_empty_filter = len(cleaned)
    dropped_empty_rows = raw_rows - after_empty_filter

    # Remove duplicate rows (deduplicate by Question+Answer for FAQ schemas)
    if "question" in col_lookup and "answer" in col_lookup:
        cleaned = cleaned.drop_duplicates(
            subset=[col_lookup["question"], col_lookup["answer"]],
            keep="first",
        ).reset_index(drop=True)
    else:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned_rows = len(cleaned)
    dropped_duplicate_rows = after_empty_filter - cleaned_rows

    if cleaned_rows == 0:
        raise ValueError("No valid records remained after cleaning the dataset.")

    stats = DatasetStats(
        source_name=source_name,
        raw_rows=raw_rows,
        cleaned_rows=cleaned_rows,
        dropped_empty_rows=dropped_empty_rows,
        dropped_duplicate_rows=dropped_duplicate_rows,
        columns=list(cleaned.columns),
    )
    return DatasetLoadResult(df=cleaned, stats=stats)


def load_dataset(
    source: Union[str, Path, BinaryIO],
    filename: str | None = None,
) -> DatasetLoadResult:
    """Load and clean a CSV or JSON dataset from a file path or binary stream."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        resolved_name = filename or path.name
        ext = path.suffix.lower()
        raw_bytes = path.read_bytes()
    else:
        resolved_name = filename or getattr(source, "name", "uploaded_dataset")
        ext = Path(resolved_name).suffix.lower()
        if hasattr(source, "seek"):
            source.seek(0)
        data = source.read()
        raw_bytes = data.encode("utf-8") if isinstance(data, str) else data

    if not raw_bytes:
        raise ValueError(f"Dataset file '{resolved_name}' is empty.")

    if ext == ".csv":
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")
            except Exception as exc:
                raise ValueError(f"Failed to parse CSV '{resolved_name}': {exc}") from exc
        except Exception as exc:
            raise ValueError(f"Failed to parse CSV '{resolved_name}': {exc}") from exc
    elif ext == ".json":
        df = _load_json_to_dataframe(raw_bytes)
    else:
        raise ValueError(f"Unsupported dataset format '{ext}'. Please provide a .csv or .json file.")

    return clean_dataframe(df, source_name=resolved_name)
