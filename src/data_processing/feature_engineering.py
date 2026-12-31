
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transactions_cleaned.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transactions_with_features.csv"
)


def add_historical_features(df, entity_columns, prefix, include_max=False):
    """
    Calculate historical transaction features using only earlier steps.

    Transactions within the same step are aggregated together.
    Therefore, no transaction can use another transaction from
    its own step as historical information.
    """

    # Aggregate transactions for each entity and step.
    step_data = (
        df.groupby(
            entity_columns + ["step"],
            as_index=False,
            sort=False
        )
        .agg(
            step_count=("amount", "size"),
            step_amount_sum=("amount", "sum"),
            step_max_amount=("amount", "max")
        )
    )

    # Sort chronologically within each entity.
    step_data = step_data.sort_values(
        entity_columns + ["step"]
    ).reset_index(drop=True)

    grouped = step_data.groupby(
        entity_columns,
        sort=False
    )

    # Cumulative values minus current-step values
    # give us information from earlier steps only.
    step_data[f"{prefix}_previous_txn_count"] = (
        grouped["step_count"].cumsum()
        - step_data["step_count"]
    )

    previous_amount_sum = (
        grouped["step_amount_sum"].cumsum()
        - step_data["step_amount_sum"]
    )

    previous_count = step_data[
        f"{prefix}_previous_txn_count"
    ]

    step_data[f"{prefix}_previous_avg_amount"] = (
        previous_amount_sum
        .div(previous_count)
        .where(previous_count > 0, 0)
    )

    # Previous maximum is the cumulative maximum
    # shifted by one observed step for each entity.
    if include_max:
        step_data[f"{prefix}_previous_max_amount"] = (
            grouped["step_max_amount"]
            .transform(lambda values: values.cummax().shift(1))
            .fillna(0)
        )

    # Keep only the historical features and merge keys.
    feature_columns = [
        f"{prefix}_previous_txn_count",
        f"{prefix}_previous_avg_amount"
    ]

    if include_max:
        feature_columns.append(
            f"{prefix}_previous_max_amount"
        )

    history = step_data[
        entity_columns + ["step"] + feature_columns
    ]

    return history


def engineer_features():
    print("\nBANKSIM HISTORICAL FEATURE ENGINEERING")
    print("=" * 65)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    original_rows = len(df)

    print("\n1. INPUT DATASET")
    print("-" * 65)
    print("Rows:", original_rows)
    print("Columns:", len(df.columns))

    required_columns = [
        "step",
        "customer",
        "merchant",
        "amount",
        "fraud"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values found in required columns."
        )

    # Preserve original transaction order through the merges.
    df["_row_id"] = range(original_rows)

    print("\n2. CUSTOMER HISTORICAL FEATURES")
    print("-" * 65)

    customer_history = add_historical_features(
        df,
        entity_columns=["customer"],
        prefix="customer",
        include_max=True
    )

    df = df.merge(
        customer_history,
        on=["customer", "step"],
        how="left",
        validate="many_to_one",
        sort=False
    )

    print("Customer historical features added.")

    print("\n3. MERCHANT HISTORICAL FEATURES")
    print("-" * 65)

    merchant_history = add_historical_features(
        df,
        entity_columns=["merchant"],
        prefix="merchant"
    )

    df = df.merge(
        merchant_history,
        on=["merchant", "step"],
        how="left",
        validate="many_to_one",
        sort=False
    )

    print("Merchant historical features added.")

    print("\n4. CUSTOMER-MERCHANT HISTORICAL FEATURES")
    print("-" * 65)

    pair_history = add_historical_features(
        df,
        entity_columns=["customer", "merchant"],
        prefix="customer_merchant"
    )

    df = df.merge(
        pair_history,
        on=["customer", "merchant", "step"],
        how="left",
        validate="many_to_one",
        sort=False
    )

    print("Customer-merchant historical features added.")

    print("\n5. AMOUNT BEHAVIOUR FEATURES")
    print("-" * 65)

    df["amount_vs_customer_previous_avg"] = (
        df["amount"]
        .div(df["customer_previous_avg_amount"])
        .where(
            df["customer_previous_avg_amount"] > 0,
            0
        )
    )

    df["amount_vs_merchant_previous_avg"] = (
        df["amount"]
        .div(df["merchant_previous_avg_amount"])
        .where(
            df["merchant_previous_avg_amount"] > 0,
            0
        )
    )

    # Restore the original transaction order.
    df = (
        df.sort_values("_row_id")
        .drop(columns=["_row_id"])
        .reset_index(drop=True)
    )

    print("\n6. FEATURE VALIDATION")
    print("-" * 65)

    if len(df) != original_rows:
        raise ValueError(
            "Row count changed during feature engineering."
        )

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

    missing_features = df[feature_columns].isnull().sum()

    print("Original rows:", original_rows)
    print("Final rows:", len(df))
    print("\nMissing values in engineered features:")
    print(missing_features.to_string())

    if missing_features.sum() > 0:
        raise ValueError(
            "Missing values found in engineered features."
        )

    # No entity should have historical activity at its first step.
    first_step = df["step"].min()
    first_step_rows = df[df["step"] == first_step]

    first_step_history = (
        first_step_rows[
            [
                "customer_previous_txn_count",
                "merchant_previous_txn_count",
                "customer_merchant_previous_txn_count"
            ]
        ].sum().sum()
    )

    print(
        "\nHistorical transaction counts at first dataset step:",
        int(first_step_history)
    )

    if first_step_history != 0:
        raise ValueError(
            "Unexpected historical activity at the first dataset step."
        )

    print("\nEngineered features:")
    for column in feature_columns:
        print("-", column)

    # The target column is retained for later model training,
    # but it was not used to calculate any historical feature.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    print("\n7. SAVING FEATURE-ENGINEERED DATASET")
    print("-" * 65)
    print("Saved to:", OUTPUT_PATH)
    print("Final dimensions:", df.shape)

    print("\nHISTORICAL FEATURE ENGINEERING COMPLETED.")


if __name__ == "__main__":
    engineer_features()
