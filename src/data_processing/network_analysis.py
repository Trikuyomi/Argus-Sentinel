
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRANSACTION_PATH = (
    PROJECT_ROOT / "data" / "raw" / "bs140513_032310.csv"
)

NETWORK_PATH = (
    PROJECT_ROOT / "data" / "raw" / "bsNET140513_032310.csv"
)


def normalize_text(series):
    return (
        series.astype("string")
        .str.strip()
        .str.strip("'")
        .str.strip()
    )


def investigate_network_dataset():

    main_df = pd.read_csv(TRANSACTION_PATH, low_memory=False)
    network_df = pd.read_csv(NETWORK_PATH, low_memory=False)

    print("\nNETWORK DATASET DUPLICATE INVESTIGATION")
    print("=" * 65)

    # 1. Exact duplicates
    print("\n1. EXACT DUPLICATES")

    print(
        "Main dataset:",
        main_df.duplicated().sum()
    )

    print(
        "Network dataset:",
        network_df.duplicated().sum()
    )

    # 2. Repeated customer-merchant relationships
    print("\n2. REPEATED CUSTOMER-MERCHANT PAIRS")

    print(
        "Network repeated pairs:",
        network_df.duplicated(
            subset=["Source", "Target"]
        ).sum()
    )

    # 3. Repeated customer-merchant-amount combinations
    print("\n3. REPEATED TRANSACTION COMBINATIONS")

    transaction_columns = [
        "Source",
        "Target",
        "Weight",
        "typeTrans",
        "fraud"
    ]

    print(
        network_df.duplicated(
            subset=transaction_columns
        ).sum(),
        "repeated complete transaction combinations"
    )

    # 4. Normalize string values for comparison
    main_compare = pd.DataFrame({
        "Source": normalize_text(main_df["customer"]),
        "Target": normalize_text(main_df["merchant"]),
        "Weight": main_df["amount"],
        "typeTrans": normalize_text(main_df["category"]),
        "fraud": main_df["fraud"]
    })

    network_compare = pd.DataFrame({
        "Source": normalize_text(network_df["Source"]),
        "Target": normalize_text(network_df["Target"]),
        "Weight": network_df["Weight"],
        "typeTrans": normalize_text(network_df["typeTrans"]),
        "fraud": network_df["fraud"]
    })

    # 5. Compare transaction combinations and their frequencies
    main_counts = (
        main_compare
        .groupby(transaction_columns, dropna=False)
        .size()
        .rename("main_count")
        .reset_index()
    )

    network_counts = (
        network_compare
        .groupby(transaction_columns, dropna=False)
        .size()
        .rename("network_count")
        .reset_index()
    )

    comparison = main_counts.merge(
        network_counts,
        on=transaction_columns,
        how="outer"
    ).fillna(0)

    comparison["main_count"] = comparison["main_count"].astype(int)
    comparison["network_count"] = comparison["network_count"].astype(int)

    print("\n4. MAIN DATASET VS NETWORK DATASET")

    print(
        "Matching transaction combinations:",
        (
            comparison["main_count"]
            == comparison["network_count"]
        ).sum()
    )

    print(
        "Mismatched transaction combinations:",
        (
            comparison["main_count"]
            != comparison["network_count"]
        ).sum()
    )

    print(
        "Combinations present only in main dataset:",
        (
            (comparison["main_count"] > 0)
            & (comparison["network_count"] == 0)
        ).sum()
    )

    print(
        "Combinations present only in network dataset:",
        (
            (comparison["network_count"] > 0)
            & (comparison["main_count"] == 0)
        ).sum()
    )

    # 6. Show examples of duplicate records
    print("\n5. EXAMPLES OF DUPLICATE NETWORK RECORDS")

    duplicates = network_df[
        network_df.duplicated(
            subset=transaction_columns,
            keep=False
        )
    ]

    print(
        duplicates
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    investigate_network_dataset()
