
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

PARTITIONS = {
    "TRAIN": DATA_DIR / "transactions_train.csv",
    "VALIDATION": DATA_DIR / "transactions_validation.csv",
    "TEST": DATA_DIR / "transactions_test.csv"
}

NUMERIC_FEATURES = [
    "step",
    "amount",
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

CATEGORICAL_FEATURES = [
    "age",
    "gender",
    "category"
]

TARGET = "fraud"


def inspect_model_features():

    print("\nMACHINE LEARNING FEATURE AUDIT")
    print("=" * 70)

    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    for name, path in PARTITIONS.items():

        print(f"\n{name} DATASET")
        print("-" * 70)

        df = pd.read_csv(path)

        missing_columns = [
            col for col in all_features + [TARGET]
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {name}: {missing_columns}"
            )

        X = df[all_features]
        y = df[TARGET]

        print("Rows:", len(df))
        print("Input features:", len(all_features))
        print("Numeric features:", len(NUMERIC_FEATURES))
        print("Categorical features:", len(CATEGORICAL_FEATURES))

        print("\nTarget distribution:")
        print(y.value_counts().sort_index().to_string())

        print("\nNumeric feature data types:")
        print(X[NUMERIC_FEATURES].dtypes.to_string())

        print("\nCategorical feature data types:")
        print(X[CATEGORICAL_FEATURES].dtypes.to_string())

        print("\nCategorical unique values:")
        for col in CATEGORICAL_FEATURES:
            print(f"{col}: {X[col].nunique()}")

        print("\nMissing input values:", int(X.isnull().sum().sum()))

        if X.isnull().sum().sum() > 0:
            raise ValueError(
                f"Missing input values found in {name}."
            )

        if not set(y.unique()).issubset({0, 1}):
            raise ValueError(
                f"Unexpected target values in {name}."
            )

    print("\nFEATURE AUDIT COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    inspect_model_features()
