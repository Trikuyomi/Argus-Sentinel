
from pathlib import Path

import pandas as pd


# Locate the project root and dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "bs140513_032310.csv"
)


def inspect_dataset():

    print("\nBANKSIM DATASET INSPECTION")
    print("=" * 50)

    # Check whether the dataset exists
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    # Load dataset
    df = pd.read_csv(DATASET_PATH, low_memory=False)

    # 1. Dataset dimensions
    print("\n1. DATASET DIMENSIONS")
    print("-" * 50)
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    # 2. Column names
    print("\n2. COLUMN NAMES")
    print("-" * 50)

    for column in df.columns:
        print(column)

    # 3. Data types
    print("\n3. DATA TYPES")
    print("-" * 50)
    print(df.dtypes)

    # 4. First five records
    print("\n4. FIRST FIVE RECORDS")
    print("-" * 50)
    print(df.head().to_string())

    # 5. Missing values
    print("\n5. MISSING VALUES")
    print("-" * 50)

    missing_values = df.isnull().sum()

    print(missing_values)

    print(
        "\nTotal missing values:",
        missing_values.sum()
    )

    # 6. Duplicate records
    print("\n6. DUPLICATE RECORDS")
    print("-" * 50)
    print("Duplicate rows:", df.duplicated().sum())

    # 7. Statistical summary
    print("\n7. NUMERICAL STATISTICAL SUMMARY")
    print("-" * 50)
    print(df.describe().to_string())

    # 8. Fraud distribution
    print("\n8. FRAUD DISTRIBUTION")
    print("-" * 50)

    if "fraud" in df.columns:

        print(df["fraud"].value_counts())

        print("\nFraud percentage:")
        print(
            (df["fraud"].value_counts(normalize=True) * 100)
            .round(2)
        )

    else:
        print("No column named 'fraud' was found.")

    print("\n" + "=" * 50)
    print("DATASET INSPECTION COMPLETED")


if __name__ == "__main__":
    inspect_dataset()
