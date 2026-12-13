"""Step 1/2 script: Audit, clean, and standardize the KIET source dataset."""

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import clean_dataframe

SECTION_NORMALIZATION_MAP = {
    "AICTE approval": "AICTE Approval",
    "AICTE disclosures": "AICTE Disclosures",
    "AICTE policy": "AICTE Policy",
    "Campus Events": "Events",
    "Campus governance": "Campus Governance",
    "Campus location": "Campus Location",
    "Campus operations": "Campus Operations",
    "Clubs": "Student Clubs",
    "Digital learning infrastructure": "Digital Learning Infrastructure",
    "Industry interaction": "Industry Interface",
    "Institution governance": "Institution Governance",
    "Institution identity": "Institution Identity",
    "Institutional identity": "Institution Identity",
    "Mandatory disclosure": "Mandatory Disclosure",
    "Placements and Careers": "Placements",
    "Student feedback": "Student Feedback",
    "Student support": "Student Support",
}


def clean_kiet_dataset(raw_path: Path, output_path: Path) -> None:
    """Clean, deduplicate columns, and normalize section labels for the KIET dataset."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Source dataset not found: {raw_path}")

    raw_df = pd.read_csv(raw_path, keep_default_na=False)
    print(f"Loaded raw dataset: {raw_path} ({raw_df.shape[0]} rows x {raw_df.shape[1]} columns)")

    # Drop redundant embedding_text column when identical to content
    cleaned_df = raw_df.copy()
    if "content" in cleaned_df.columns and "embedding_text" in cleaned_df.columns:
        identical_count = int((cleaned_df["content"] == cleaned_df["embedding_text"]).sum())
        if identical_count == len(cleaned_df):
            cleaned_df = cleaned_df.drop(columns=["embedding_text"])
            print(f"Removed redundant 'embedding_text' column (100% identical to 'content' in {identical_count} rows).")

    # Normalize inconsistent casing and synonymous section names
    if "section" in cleaned_df.columns:
        before_unique = cleaned_df["section"].nunique()
        cleaned_df["section"] = cleaned_df["section"].replace(SECTION_NORMALIZATION_MAP)
        after_unique = cleaned_df["section"].nunique()
        print(f"Normalized 'section' labels: {before_unique} -> {after_unique} unique sections.")

    # Run standard whitespace/null/deduplication pipeline
    load_result = clean_dataframe(cleaned_df, source_name=output_path.name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    load_result.df.to_csv(output_path, index=False, encoding="utf-8")

    print("\n--- Cleaned Dataset Summary ---")
    print(f"Output file: {output_path}")
    print(f"Cleaned shape: {load_result.df.shape[0]} rows x {load_result.df.shape[1]} columns")
    print(f"Dropped empty/invalid rows: {load_result.stats.dropped_empty_rows}")
    print(f"Dropped duplicate rows: {load_result.stats.dropped_duplicate_rows}")
    print(f"Columns: {load_result.stats.columns}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and standardize the KIET source dataset.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=Path("data/kiet_cleaned_dataset.csv"),
        help="Path to the raw or source KIET CSV dataset.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/kiet_cleaned_dataset.csv"),
        help="Path to save the cleaned canonical CSV dataset.",
    )
    args = parser.parse_args()
    clean_kiet_dataset(args.input_path, args.output_path)


if __name__ == "__main__":
    main()
