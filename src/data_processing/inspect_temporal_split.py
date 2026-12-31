
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transactions_with_features.csv"
)


def inspect_temporal_split():
    print("\nTEMPORAL TRAIN / VALIDATION / TEST INSPECTION")
    print("=" * 70)

    df = pd.read_csv(INPUT_PATH)

    steps = sorted(df["step"].unique())

    if len(steps) < 3:
        raise ValueError("Not enough unique steps for a temporal split.")

    # Candidate chronological boundaries: 70% / 15% / 15%.
    train_end_index = int(len(steps) * 0.70)
    validation_end_index = int(len(steps) * 0.85)

    train_steps = steps[:train_end_index]
    validation_steps = steps[train_end_index:validation_end_index]
    test_steps = steps[validation_end_index:]

    partitions = {
        "TRAIN": train_steps,
        "VALIDATION": validation_steps,
        "TEST": test_steps
    }

    print("\n1. DATASET OVERVIEW")
    print("-" * 70)
    print("Total transactions:", len(df))
    print("Unique steps:", len(steps))
    print("Step range:", min(steps), "to", max(steps))

    print("\n2. PROPOSED CHRONOLOGICAL PARTITIONS")
    print("-" * 70)

    for name, partition_steps in partitions.items():
        subset = df[df["step"].isin(partition_steps)]

        total = len(subset)
        fraud_count = int(subset["fraud"].sum())
        legitimate_count = total - fraud_count
        fraud_rate = (
            fraud_count / total * 100
            if total > 0 else 0
        )

        print(f"\n{name}")
        print("Step range:", min(partition_steps), "to", max(partition_steps))
        print("Unique steps:", len(partition_steps))
        print("Transactions:", total)
        print("Legitimate:", legitimate_count)
        print("Fraud:", fraud_count)
        print("Fraud rate: {:.4f}%".format(fraud_rate))

    print("\n3. STEP-LEVEL FRAUD DISTRIBUTION")
    print("-" * 70)

    step_summary = (
        df.groupby("step")
        .agg(
            transactions=("fraud", "size"),
            fraud_transactions=("fraud", "sum")
        )
    )

    step_summary["fraud_rate_percent"] = (
        step_summary["fraud_transactions"]
        / step_summary["transactions"]
        * 100
    )

    print("\nFirst 5 steps:")
    print(step_summary.head().round(3).to_string())

    print("\nLast 5 steps:")
    print(step_summary.tail().round(3).to_string())

    print("\n4. SPLIT VALIDATION")
    print("-" * 70)

    if max(train_steps) >= min(validation_steps):
        raise ValueError("Training and validation steps overlap.")

    if max(validation_steps) >= min(test_steps):
        raise ValueError("Validation and test steps overlap.")

    print("Training occurs before validation: YES")
    print("Validation occurs before testing: YES")
    print("Step overlap between partitions: NONE")

    print("\nTEMPORAL SPLIT INSPECTION COMPLETED.")


if __name__ == "__main__":
    inspect_temporal_split()
