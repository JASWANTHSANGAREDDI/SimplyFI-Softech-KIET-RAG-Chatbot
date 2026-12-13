"""Document formatting and text chunking utilities."""

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Document:
    """A searchable text unit derived from a dataset record."""

    doc_id: str
    text: str
    record_index: int
    chunk_index: int
    source_file: str
    metadata: dict[str, Any]


def _build_structured_source_parts(
    record: dict[str, Any],
    col_lookup: dict[str, str],
) -> tuple[str, str] | None:
    """Build (header_prefix, body_text) for rich source-record datasets without duplicating content."""
    has_body = "embedding_text" in col_lookup or "content" in col_lookup
    has_structured_meta = any(
        key in col_lookup for key in ("record_id", "campus_code", "section", "source_title")
    )
    if not (has_body and has_structured_meta):
        return None

    body = ""
    if "embedding_text" in col_lookup:
        body = str(record.get(col_lookup["embedding_text"], "")).strip()
    if not body and "content" in col_lookup:
        body = str(record.get(col_lookup["content"], "")).strip()
    if not body:
        return None

    header_fields: list[str] = []
    field_specs = [
        ("campus_code", "Campus"),
        ("section", "Section"),
        ("subsection", "Subsection"),
        ("source_title", "Source"),
    ]
    for col_key, label in field_specs:
        if col_key in col_lookup:
            val = str(record.get(col_lookup[col_key], "")).strip()
            if val:
                header_fields.append(f"{label}: {val}")

    header = " | ".join(header_fields)
    return header, body


def format_record_text(record: dict[str, Any], columns: list[str] | None = None) -> str:
    """Convert a cleaned dataset record into structured searchable text."""
    ordered_cols = columns if columns is not None else list(record.keys())
    col_lookup = {col.lower(): col for col in ordered_cols}

    # Format FAQ-style records cleanly while retaining any extra columns
    if "question" in col_lookup and "answer" in col_lookup:
        q_col = col_lookup["question"]
        a_col = col_lookup["answer"]
        parts = [f"Question: {record[q_col]}", f"Answer: {record[a_col]}"]
        for col in ordered_cols:
            if col not in (q_col, a_col) and str(record.get(col, "")).strip():
                parts.append(f"{col}: {record[col]}")
        return " | ".join(parts)

    # Format rich institutional source datasets without duplicating content & embedding_text
    structured = _build_structured_source_parts(record, col_lookup)
    if structured is not None:
        header, body = structured
        return f"{header}\n{body}" if header else body

    parts = []
    for col in ordered_cols:
        val = str(record.get(col, "")).strip()
        if val:
            parts.append(f"{col}: {val}")
    return " | ".join(parts)


def chunk_text(text: str, max_chars: int = 1500, overlap_chars: int = 120) -> list[str]:
    """Split long text into overlapping chunks at word boundaries."""
    normalized = " ".join(text.split())
    if not normalized:
        return []
    if max_chars <= 0 or len(normalized) <= max_chars:
        return [normalized]

    overlap = max(0, min(overlap_chars, max_chars // 2))
    chunks: list[str] = []
    start = 0
    length = len(normalized)

    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            split_pos = max(
                normalized.rfind(". ", start + max_chars // 2, end),
                normalized.rfind(" ", start + max_chars // 2, end),
            )
            if split_pos > start:
                end = split_pos + (1 if normalized[split_pos] == "." else 0)

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def prepare_documents(
    df: pd.DataFrame,
    source_file: str = "dataset",
    max_chars: int = 1500,
    overlap_chars: int = 120,
    exclude_policy_records: bool = True,
) -> list[Document]:
    """Convert all rows in a cleaned DataFrame into searchable Document objects."""
    if df is None or df.empty:
        return []

    columns = list(df.columns)
    col_lookup = {col.lower(): col for col in columns}
    source_type_col = col_lookup.get("source_type")
    documents: list[Document] = []

    for row_idx, row in df.iterrows():
        record = {col: str(row[col]).strip() for col in columns}

        # Skip meta dataset_policy rows (e.g., META-001) so they do not hijack factual queries
        if exclude_policy_records and source_type_col:
            if record.get(source_type_col, "").lower() == "dataset_policy":
                continue

        structured = _build_structured_source_parts(record, col_lookup)
        if structured is not None:
            header, body = structured
            header_prefix = f"{header}\n" if header else ""
            body_budget = max(200, max_chars - len(header_prefix))
            body_chunks = chunk_text(body, max_chars=body_budget, overlap_chars=overlap_chars)
            chunks = [f"{header_prefix}{chunk}" for chunk in body_chunks]
        else:
            full_text = format_record_text(record, columns=columns)
            if not full_text:
                continue
            chunks = chunk_text(full_text, max_chars=max_chars, overlap_chars=overlap_chars)

        for chunk_idx, chunk in enumerate(chunks):
            doc_id = f"rec_{row_idx}_chunk_{chunk_idx}"
            documents.append(
                Document(
                    doc_id=doc_id,
                    text=chunk,
                    record_index=int(row_idx),
                    chunk_index=chunk_idx,
                    source_file=source_file,
                    metadata=record,
                )
            )

    return documents
