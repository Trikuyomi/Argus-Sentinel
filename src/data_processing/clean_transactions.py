
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = (
    PROJECT_ROOT / "data" / "raw" / "bs140513_032310.csv"
)

PROCESSED_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"
)


def clean_transactions():

    print("\nBANKSIM TRANSACTION CLEANING")
    print("=" * 65)

    # 1. Load original dataset
    df = pd.read_csv(RAW_PATH, low_memory=False)

    print("\n1. ORIGINAL DATASET")
    print("-" * 65)

    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    # 2. Clean text columns
    print("\n2. CLEANING TEXT VALUES")
    print("-" * 65)

    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:

        df[column] = (
            df[column]
            .str.strip()
            .str.strip("'")
            .str.strip()
        )

    print("Text columns cleaned:", list(text_columns))

    # 3. Verify data types
    print("\n3. DATA TYPES")
    print("-" * 65)

    print(df.dtypes.to_string())

    # 4. Check missing values
    print("\n4. MISSING VALUES")
    print("-" * 65)

    missing_values = df.isnull().sum()

    print(missing_values.to_string())
    print("Total missing values:", missing_values.sum())

    # 5. Check duplicate records
    print("\n5. DUPLICATE RECORDS")
    print("-" * 65)

    duplicate_count = df.duplicated().sum()

    print("Exact duplicate records:", duplicate_count)

    # 6. Validate target column
    print("\n6. TARGET VALIDATION")
    print("-" * 65)

    print("Fraud values:", sorted(df["fraud"].unique()))

    if not set(df["fraud"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected values found in fraud column.")

    print("\nFraud distribution:")
    print(df["fraud"].value_counts().to_string())

    # 7. Check numerical fields
    print("\n7. NUMERICAL VALIDATION")
    print("-" * 65)

    print("Negative transaction amounts:", (df["amount"] < 0).sum())
    print("Zero transaction amounts:", (df["amount"] == 0).sum())

    # 8. Check categorical values after cleaning
    print("\n8. CLEANED CATEGORY EXAMPLES")
    print("-" * 65)

    for column in ["customer", "merchant", "age", "gender", "category"]:
        print(f"{column}: {df[column].head(3).tolist()}")

    # 9. Save processed dataset
    PROCESSED_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        PROCESSED_PATH,
        index=False,
        encoding="utf-8"
    )

    print("\n9. SAVING CLEANED DATASET")
    print("-" * 65)

    print("Saved to:", PROCESSED_PATH)
    print("Final dimensions:", df.shape)

    print("\nCLEANING COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    clean_transactions()
