
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

NETWORK_PATH = (
    PROJECT_ROOT / "data" / "raw" / "bsNET140513_032310.csv"
)


def analyze_duplicates():

    df = pd.read_csv(NETWORK_PATH, low_memory=False)

    print("\nNETWORK DUPLICATE ANALYSIS")
    print("=" * 65)

    # 1. Total records and exact duplicates
    print("\n1. RECORD SUMMARY")
    print("-" * 65)

    print("Total records:", len(df))
    print("Unique records:", len(df.drop_duplicates()))
    print("Exact duplicates:", df.duplicated().sum())

    # 2. Duplicate records grouped by transaction category
    print("\n2. DUPLICATES BY TRANSACTION CATEGORY")
    print("-" * 65)

    duplicate_rows = df[df.duplicated(keep=False)]

    print(
        duplicate_rows["typeTrans"]
        .value_counts()
        .to_string()
    )

    # 3. Duplicate records grouped by fraud class
    print("\n3. DUPLICATES BY FRAUD CLASS")
    print("-" * 65)

    print(
        duplicate_rows["fraud"]
        .value_counts()
        .to_string()
    )

    # 4. Duplicate customer-merchant combinations
    print("\n4. MOST FREQUENT CUSTOMER-MERCHANT PAIRS")
    print("-" * 65)

    pair_counts = (
        df.groupby(["Source", "Target"])
        .size()
        .sort_values(ascending=False)
    )

    print(pair_counts.head(10).to_string())

    # 5. Duplicate transaction combinations
    print("\n5. MOST FREQUENT COMPLETE TRANSACTION COMBINATIONS")
    print("-" * 65)

    combination_counts = (
        df.groupby(
            ["Source", "Target", "Weight", "typeTrans", "fraud"],
            dropna=False
        )
        .size()
        .sort_values(ascending=False)
    )

    print(
        combination_counts[combination_counts > 1]
        .head(10)
        .to_string()
    )

    # 6. Fraud distribution before and after deduplication
    print("\n6. FRAUD DISTRIBUTION COMPARISON")
    print("-" * 65)

    print("\nOriginal dataset:")
    print(df["fraud"].value_counts().to_string())

    unique_df = df.drop_duplicates()

    print("\nAfter exact duplicate removal:")
    print(unique_df["fraud"].value_counts().to_string())

    print("\nAnalysis completed.")


if __name__ == "__main__":
    analyze_duplicates()
