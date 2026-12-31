
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"
)

FIGURE_PATH = PROJECT_ROOT / "outputs" / "figures"
REPORT_PATH = PROJECT_ROOT / "outputs" / "reports"


def run_eda():

    FIGURE_PATH.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    sns.set_theme(style="whitegrid")

    print("\nBANKSIM EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    # --------------------------------------------------
    # 1. BASIC DATASET SUMMARY
    # --------------------------------------------------

    total_transactions = len(df)
    total_fraud = int(df["fraud"].sum())
    total_legitimate = total_transactions - total_fraud

    fraud_rate = (total_fraud / total_transactions) * 100

    print("\n1. DATASET SUMMARY")
    print("-" * 65)

    print("Total transactions:", total_transactions)
    print("Legitimate transactions:", total_legitimate)
    print("Fraudulent transactions:", total_fraud)
    print(f"Fraud percentage: {fraud_rate:.2f}%")

    # --------------------------------------------------
    # 2. FRAUD DISTRIBUTION
    # --------------------------------------------------

    print("\n2. FRAUD DISTRIBUTION")
    print("-" * 65)

    fraud_counts = df["fraud"].value_counts().sort_index()

    print(fraud_counts.to_string())

    plt.figure(figsize=(8, 5))

    sns.barplot(
        x=["Legitimate", "Fraudulent"],
        y=[total_legitimate, total_fraud]
    )

    plt.title("Legitimate vs Fraudulent Transactions")
    plt.xlabel("Transaction Type")
    plt.ylabel("Number of Transactions")

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "fraud_distribution.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # 3. CATEGORY-WISE FRAUD RATE
    # --------------------------------------------------

    print("\n3. CATEGORY-WISE FRAUD ANALYSIS")
    print("-" * 65)

    category_stats = (
        df.groupby("category")["fraud"]
        .agg(
            total_transactions="count",
            fraudulent_transactions="sum",
            fraud_rate="mean"
        )
    )

    category_stats["fraud_rate"] *= 100

    category_stats = category_stats.sort_values(
        "fraud_rate",
        ascending=False
    )

    print(category_stats.round(2).to_string())

    plt.figure(figsize=(11, 7))

    sns.barplot(
        data=category_stats.reset_index(),
        x="fraud_rate",
        y="category"
    )

    plt.title("Fraud Rate by Transaction Category")
    plt.xlabel("Fraud Rate (%)")
    plt.ylabel("Transaction Category")

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "fraud_rate_by_category.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # 4. TRANSACTION AMOUNT DISTRIBUTION
    # --------------------------------------------------

    print("\n4. TRANSACTION AMOUNT ANALYSIS")
    print("-" * 65)

    amount_stats = (
        df.groupby("fraud")["amount"]
        .agg(["count", "mean", "median", "min", "max"])
    )

    print(amount_stats.round(2).to_string())

    # Log transformation is used only for visualisation.
    # Original transaction amounts remain unchanged.

    plt.figure(figsize=(10, 6))

    for fraud_value, label in [(0, "Legitimate"), (1, "Fraudulent")]:

        values = df.loc[
            df["fraud"] == fraud_value,
            "amount"
        ]

        sns.histplot(
            values,
            bins=60,
            stat="density",
            element="step",
            fill=False,
            log_scale=(False, False),
            label=label
        )

    plt.xscale("log")
    plt.title("Transaction Amount Distribution")
    plt.xlabel("Transaction Amount (log scale)")
    plt.ylabel("Density")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "transaction_amount_distribution.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # 5. FRAUD TREND OVER TIME
    # --------------------------------------------------

    print("\n5. FRAUD TREND OVER TIME")
    print("-" * 65)

    time_stats = (
        df.groupby("step")["fraud"]
        .agg(
            total_transactions="count",
            fraudulent_transactions="sum",
            fraud_rate="mean"
        )
    )

    time_stats["fraud_rate"] *= 100

    print("\nHighest fraud-rate steps:")
    print(
        time_stats
        .sort_values("fraud_rate", ascending=False)
        .head(10)
        .round(2)
        .to_string()
    )

    plt.figure(figsize=(12, 6))

    plt.plot(
        time_stats.index,
        time_stats["fraud_rate"]
    )

    plt.title("Fraud Rate Across Transaction Steps")
    plt.xlabel("Transaction Step")
    plt.ylabel("Fraud Rate (%)")

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "fraud_trend_over_time.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # 6. GENERATE EDA REPORT
    # --------------------------------------------------

    report = f"""
BANKSIM EXPLORATORY DATA ANALYSIS REPORT
=========================================

DATASET SUMMARY
---------------
Total transactions: {total_transactions}
Legitimate transactions: {total_legitimate}
Fraudulent transactions: {total_fraud}
Fraud percentage: {fraud_rate:.2f}%

CATEGORY-WISE FRAUD ANALYSIS
----------------------------
{category_stats.round(2).to_string()}

TRANSACTION AMOUNT ANALYSIS
---------------------------
{amount_stats.round(2).to_string()}

HIGHEST FRAUD-RATE TIME STEPS
-----------------------------
{time_stats.sort_values('fraud_rate', ascending=False).head(10).round(2).to_string()}

NOTE:
Transaction steps are dataset time intervals,
not actual calendar dates or clock times.
"""

    report_file = REPORT_PATH / "eda_report.txt"

    report_file.write_text(
        report,
        encoding="utf-8"
    )

    # --------------------------------------------------
    # 7. FINAL OUTPUT
    # --------------------------------------------------

    print("\n6. EDA OUTPUTS")
    print("-" * 65)

    print("Figures saved in:", FIGURE_PATH)
    print("EDA report saved in:", report_file)

    print("\nGenerated figures:")

    for file in sorted(FIGURE_PATH.glob("*.png")):
        print("-", file.name)

    print("\nEDA COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    run_eda()
