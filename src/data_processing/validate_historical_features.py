
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transactions_with_features.csv"
)


def validate_historical_features():
    print("\nHISTORICAL FEATURE VALIDATION")
    print("=" * 65)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    print("\n1. DATASET CHECK")
    print("-" * 65)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    if len(df) != 594643:
        raise ValueError("Unexpected transaction row count.")

    feature_columns = [
        "customer_previous_txn_count",
        "customer_previous_avg_amount",
        "customer_previous_max_amount",
        "merchant_previous_txn_count",
        "merchant_previous_avg_amount",
        "customer_merchant_previous_txn_count",
        "customer_merchant_previous_avg_amount",
        "amount_vs_customer_previous_avg",
        "amount_vs_merchant_previous_avg"
    ]

    missing = df[feature_columns].isnull().sum()

    if missing.sum() > 0:
        raise ValueError("Missing values found in historical features.")

    if not np.isfinite(df[feature_columns].to_numpy()).all():
        raise ValueError("Infinite or non-finite feature values found.")

    count_columns = [
        "customer_previous_txn_count",
        "merchant_previous_txn_count",
        "customer_merchant_previous_txn_count"
    ]

    if (df[count_columns] < 0).any().any():
        raise ValueError("Negative historical transaction count found.")

    print("Missing feature values: 0")
    print("Non-finite feature values: 0")
    print("Negative historical counts: 0")

    print("\n2. INDEPENDENT HISTORICAL CALCULATION")
    print("-" * 65)

    # Select a reproducible sample of transactions.
    sample = df.sample(
        n=25,
        random_state=42
    )

    checks_passed = 0

    for _, row in sample.iterrows():

        # Only transactions from strictly earlier steps.
        earlier_customer = df[
            (df["customer"] == row["customer"])
            & (df["step"] < row["step"])
        ]

        earlier_merchant = df[
            (df["merchant"] == row["merchant"])
            & (df["step"] < row["step"])
        ]

        earlier_pair = df[
            (df["customer"] == row["customer"])
            & (df["merchant"] == row["merchant"])
            & (df["step"] < row["step"])
        ]

        # Independently calculate expected customer history.
        expected_customer_count = len(earlier_customer)

        expected_customer_avg = (
            earlier_customer["amount"].mean()
            if expected_customer_count > 0
            else 0
        )

        expected_customer_max = (
            earlier_customer["amount"].max()
            if expected_customer_count > 0
            else 0
        )

        # Independently calculate expected merchant history.
        expected_merchant_count = len(earlier_merchant)

        expected_merchant_avg = (
            earlier_merchant["amount"].mean()
            if expected_merchant_count > 0
            else 0
        )

        # Independently calculate expected pair history.
        expected_pair_count = len(earlier_pair)

        expected_pair_avg = (
            earlier_pair["amount"].mean()
            if expected_pair_count > 0
            else 0
        )

        # Compare saved features with independently calculated values.
        comparisons = [
            (
                row["customer_previous_txn_count"],
                expected_customer_count
            ),
            (
                row["customer_previous_avg_amount"],
                expected_customer_avg
            ),
            (
                row["customer_previous_max_amount"],
                expected_customer_max
            ),
            (
                row["merchant_previous_txn_count"],
                expected_merchant_count
            ),
            (
                row["merchant_previous_avg_amount"],
                expected_merchant_avg
            ),
            (
                row["customer_merchant_previous_txn_count"],
                expected_pair_count
            ),
            (
                row["customer_merchant_previous_avg_amount"],
                expected_pair_avg
            )
        ]

        for actual, expected in comparisons:
            if not np.isclose(
                actual,
                expected,
                rtol=1e-6,
                atol=1e-6
            ):
                raise ValueError(
                    "Historical feature mismatch found "
                    f"at step {row['step']}."
                )

        # Verify amount comparison ratios.
        expected_customer_ratio = (
            row["amount"] / expected_customer_avg
            if expected_customer_avg > 0
            else 0
        )

        expected_merchant_ratio = (
            row["amount"] / expected_merchant_avg
            if expected_merchant_avg > 0
            else 0
        )

        if not np.isclose(
            row["amount_vs_customer_previous_avg"],
            expected_customer_ratio,
            rtol=1e-6,
            atol=1e-6
        ):
            raise ValueError(
                "Customer amount ratio mismatch found."
            )

        if not np.isclose(
            row["amount_vs_merchant_previous_avg"],
            expected_merchant_ratio,
            rtol=1e-6,
            atol=1e-6
        ):
            raise ValueError(
                "Merchant amount ratio mismatch found."
            )

        checks_passed += 1

    print("Sample transactions independently checked:", checks_passed)
    print("Historical feature comparisons: PASSED")
    print("Amount ratio comparisons: PASSED")

    print("\n3. FEATURE SUMMARY")
    print("-" * 65)

    print(
        df[feature_columns]
        .describe()
        .round(3)
        .to_string()
    )

    print("\n4. TARGET COLUMN CHECK")
    print("-" * 65)

    print("Fraud column retained:", "fraud" in df.columns)
    print(
        "Fraud was not used in historical aggregations "
        "in the feature engineering script."
    )

    print("\nALL HISTORICAL FEATURE VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    validate_historical_features()
