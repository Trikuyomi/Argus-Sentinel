
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transactions_with_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def create_temporal_split():
    print("\nCREATING TEMPORAL DATASET SPLITS")
    print("=" * 65)

    df = pd.read_csv(INPUT_PATH)

    # Fixed chronological boundaries approved after inspection.
    train = df[df["step"].between(0, 124)].copy()
    validation = df[df["step"].between(125, 152)].copy()
    test = df[df["step"].between(153, 179)].copy()

    datasets = {
        "train": train,
        "validation": validation,
        "test": test
    }

    print("\n1. PARTITION SUMMARY")
    print("-" * 65)

    for name, subset in datasets.items():
        fraud_count = int(subset["fraud"].sum())
        total = len(subset)
        legitimate_count = total - fraud_count
        fraud_rate = fraud_count / total * 100

        print(f"\n{name.upper()}")
        print("Rows:", total)
        print("Fraud:", fraud_count)
        print("Legitimate:", legitimate_count)
        print("Fraud rate: {:.4f}%".format(fraud_rate))
        print(
            "Step range:",
            subset["step"].min(),
            "to",
            subset["step"].max()
        )

    print("\n2. VALIDATING PARTITIONS")
    print("-" * 65)

    expected_rows = 594643

    if sum(len(part) for part in datasets.values()) != expected_rows:
        raise ValueError("Total partition row count is incorrect.")

    if train["step"].max() >= validation["step"].min():
        raise ValueError("Training and validation overlap.")

    if validation["step"].max() >= test["step"].min():
        raise ValueError("Validation and test overlap.")

    if set(train["step"]) & set(validation["step"]):
        raise ValueError("Training and validation share steps.")

    if set(train["step"]) & set(test["step"]):
        raise ValueError("Training and test share steps.")

    if set(validation["step"]) & set(test["step"]):
        raise ValueError("Validation and test share steps.")

    if sum(int(part["fraud"].sum()) for part in datasets.values()) != 7200:
        raise ValueError("Fraud count does not match original dataset.")

    print("Total rows preserved: YES")
    print("Fraud count preserved: YES")
    print("Chronological order preserved: YES")
    print("Step overlap: NONE")

    print("\n3. SAVING DATASETS")
    print("-" * 65)

    for name, subset in datasets.items():
        output_path = OUTPUT_DIR / f"transactions_{name}.csv"

        subset.to_csv(
            output_path,
            index=False,
            encoding="utf-8"
        )

        print(f"{name.upper()} saved to:")
        print(output_path)

    print("\nTEMPORAL SPLITTING COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    create_temporal_split()
