
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRANSACTION_PATH = (
    PROJECT_ROOT / "data" / "raw" / "bs140513_032310.csv"
)

NETWORK_PATH = (
    PROJECT_ROOT / "data" / "raw" / "bsNET140513_032310.csv"
)


def profile_transactions():

    df = pd.read_csv(TRANSACTION_PATH, low_memory=False)

    print("\nBANKSIM FEATURE PROFILING")
    print("=" * 60)

    # 1. Unique values and cardinality
    print("\n1. FEATURE CARDINALITY")
    print("-" * 60)

    for column in df.columns:
        print(
            f"{column}: {df[column].nunique()} unique values"
        )

    # 2. Categorical value distributions
    categorical_columns = [
        "age",
        "gender",
        "category"
    ]

    for column in categorical_columns:

        print(f"\n2. VALUE DISTRIBUTION: {column.upper()}")
        print("-" * 60)
        print(df[column].value_counts().to_string())

    # 3. Fraud distribution by category
    print("\n3. FRAUD RATE BY TRANSACTION CATEGORY")
    print("-" * 60)

    category_fraud = (
        df.groupby("category")["fraud"]
        .agg(
            total_transactions="count",
            fraud_transactions="sum",
            fraud_rate="mean"
        )
    )

    category_fraud["fraud_rate"] *= 100

    print(
        category_fraud
        .sort_values("fraud_rate", ascending=False)
        .round(2)
        .to_string()
    )

    # 4. Transaction amount by fraud class
    print("\n4. AMOUNT DISTRIBUTION BY FRAUD CLASS")
    print("-" * 60)

    print(
        df.groupby("fraud")["amount"]
        .describe()
        .round(2)
        .to_string()
    )

    # 5. Fraud rate by age code
    print("\n5. FRAUD RATE BY AGE CODE")
    print("-" * 60)

    age_fraud = (
        df.groupby("age")["fraud"]
        .agg(
            total_transactions="count",
            fraud_transactions="sum",
            fraud_rate="mean"
        )
    )

    age_fraud["fraud_rate"] *= 100

    print(age_fraud.round(2).to_string())

    # 6. Fraud rate by gender
    print("\n6. FRAUD RATE BY GENDER")
    print("-" * 60)

    gender_fraud = (
        df.groupby("gender")["fraud"]
        .agg(
            total_transactions="count",
            fraud_transactions="sum",
            fraud_rate="mean"
        )
    )

    gender_fraud["fraud_rate"] *= 100

    print(gender_fraud.round(2).to_string())

    # 7. Transaction timeline
    print("\n7. TRANSACTION TIMELINE")
    print("-" * 60)

    print("Minimum step:", df["step"].min())
    print("Maximum step:", df["step"].max())
    print("Unique steps:", df["step"].nunique())

    fraud_by_step = (
        df.groupby("step")["fraud"]
        .agg(
            total_transactions="count",
            fraud_transactions="sum"
        )
    )

    print("\nSteps with the highest fraud counts:")
    print(
        fraud_by_step
        .sort_values("fraud_transactions", ascending=False)
        .head(10)
        .to_string()
    )


def inspect_network_dataset():

    print("\n\nBANKSIM NETWORK DATASET INSPECTION")
    print("=" * 60)

    if not NETWORK_PATH.exists():
        print("Network dataset not found.")
        return

    network_df = pd.read_csv(
        NETWORK_PATH,
        low_memory=False
    )

    print("\nDimensions:", network_df.shape)

    print("\nColumns:")
    print(network_df.columns.tolist())

    print("\nData types:")
    print(network_df.dtypes)

    print("\nFirst five records:")
    print(network_df.head().to_string())

    print("\nMissing values:")
    print(network_df.isnull().sum().to_string())

    print("\nDuplicate records:")
    print(network_df.duplicated().sum())


if __name__ == "__main__":

    profile_transactions()
    inspect_network_dataset()
