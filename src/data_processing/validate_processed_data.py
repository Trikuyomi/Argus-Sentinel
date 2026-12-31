
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "bs140513_032310.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"


def validate_dataset():

    print("\nPROCESSED DATASET VALIDATION")
    print("=" * 65)

    original = pd.read_csv(RAW_PATH, low_memory=False)
    cleaned = pd.read_csv(CLEAN_PATH, low_memory=False)

    # 1. Dimensions
    print("\n1. DIMENSION CHECK")
    print("-" * 65)

    print("Original:", original.shape)
    print("Processed:", cleaned.shape)

    assert original.shape == cleaned.shape, "Dimension mismatch!"

    # 2. Column validation
    print("\n2. COLUMN CHECK")
    print("-" * 65)

    print("Columns match:", list(original.columns) == list(cleaned.columns))

    assert list(original.columns) == list(cleaned.columns)

    # 3. Target distribution
    print("\n3. FRAUD DISTRIBUTION")
    print("-" * 65)

    print(cleaned["fraud"].value_counts().to_string())

    assert cleaned["fraud"].value_counts().to_dict() == (
        original["fraud"].value_counts().to_dict()
    )

    # 4. Text cleaning validation
    print("\n4. TEXT CLEANING CHECK")
    print("-" * 65)

    text_columns = cleaned.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:

        has_outer_quotes = cleaned[column].str.startswith("'").any() or (
            cleaned[column].str.endswith("'").any()
        )

        print(f"{column}: outer quotes present = {has_outer_quotes}")

        assert not has_outer_quotes, (
            f"Uncleaned quotes found in {column}"
        )

    # 5. Missing values
    print("\n5. MISSING VALUE CHECK")
    print("-" * 65)

    print("Total missing values:", cleaned.isnull().sum().sum())

    assert cleaned.isnull().sum().sum() == 0

    # 6. Duplicate check
    print("\n6. DUPLICATE CHECK")
    print("-" * 65)

    print("Exact duplicates:", cleaned.duplicated().sum())

    assert cleaned.duplicated().sum() == 0

    # 7. Zero amount inspection
    print("\n7. ZERO-AMOUNT TRANSACTIONS")
    print("-" * 65)

    zero_amount = cleaned[cleaned["amount"] == 0]

    print("Zero-amount records:", len(zero_amount))
    print("\nFraud distribution:")
    print(zero_amount["fraud"].value_counts().to_string())

    # 8. Final result
    print("\n" + "=" * 65)
    print("ALL DATASET VALIDATION CHECKS PASSED.")
    print("=" * 65)


if __name__ == "__main__":
    validate_dataset()
