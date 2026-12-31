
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


def run_behavioral_analysis():

    df = pd.read_csv(DATA_PATH)

    FIGURE_PATH.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.mkdir(parents=True, exist_ok=True)

    print("\nCUSTOMER AND MERCHANT BEHAVIOURAL ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------
    # 1. CUSTOMER BEHAVIOUR
    # --------------------------------------------------

    customer_stats = (
        df.groupby("customer")
        .agg(
            total_transactions=("fraud", "count"),
            fraudulent_transactions=("fraud", "sum"),
            average_amount=("amount", "mean"),
            total_amount=("amount", "sum")
        )
    )

    customer_stats["fraud_rate"] = (
        customer_stats["fraudulent_transactions"]
        / customer_stats["total_transactions"]
    ) * 100

    print("\n1. CUSTOMER SUMMARY")
    print("-" * 70)

    print("Unique customers:", len(customer_stats))
    print(
        "Customers with at least one fraudulent transaction:",
        (customer_stats["fraudulent_transactions"] > 0).sum()
    )

    print("\nTop 10 customers by transaction volume:")

    print(
        customer_stats
        .sort_values("total_transactions", ascending=False)
        .head(10)
        .round(2)
        .to_string()
    )

    print("\nTop 10 customers by fraudulent transaction count:")

    print(
        customer_stats
        .sort_values(
            "fraudulent_transactions",
            ascending=False
        )
        .head(10)
        .round(2)
        .to_string()
    )

    # --------------------------------------------------
    # 2. CUSTOMER TRANSACTION FREQUENCY
    # --------------------------------------------------

    plt.figure(figsize=(10, 6))

    sns.histplot(
        customer_stats["total_transactions"],
        bins=40
    )

    plt.title("Distribution of Transactions per Customer")
    plt.xlabel("Number of Transactions")
    plt.ylabel("Number of Customers")

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "customer_transaction_frequency.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # 3. MERCHANT BEHAVIOUR
    # --------------------------------------------------

    merchant_stats = (
        df.groupby("merchant")
        .agg(
            total_transactions=("fraud", "count"),
            fraudulent_transactions=("fraud", "sum"),
            average_amount=("amount", "mean"),
            total_amount=("amount", "sum")
        )
    )

    merchant_stats["fraud_rate"] = (
        merchant_stats["fraudulent_transactions"]
        / merchant_stats["total_transactions"]
    ) * 100

    print("\n2. MERCHANT SUMMARY")
    print("-" * 70)

    print("Unique merchants:", len(merchant_stats))

    print("\nTop 10 merchants by transaction volume:")

    print(
        merchant_stats
        .sort_values("total_transactions", ascending=False)
        .head(10)
        .round(2)
        .to_string()
    )

    # Only show merchants with at least 30 transactions
    # when ranking fraud rates.

    eligible_merchants = merchant_stats[
        merchant_stats["total_transactions"] >= 30
    ]

    print("\nMerchant fraud rates (minimum 30 transactions):")

    print(
        eligible_merchants
        .sort_values("fraud_rate", ascending=False)
        .round(2)
        .to_string()
    )

    # --------------------------------------------------
    # 4. MERCHANT FRAUD RATE VISUALISATION
    # --------------------------------------------------

    merchant_plot = (
        eligible_merchants
        .sort_values("fraud_rate", ascending=False)
        .reset_index()
    )

    plt.figure(figsize=(11, 7))

    sns.barplot(
        data=merchant_plot,
        x="fraud_rate",
        y="merchant"
    )

    plt.title("Fraud Rate by Merchant")
    plt.xlabel("Fraud Rate (%)")
    plt.ylabel("Merchant")

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "merchant_fraud_rate.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # 5. CUSTOMER-MERCHANT RELATIONSHIPS
    # --------------------------------------------------

    pair_stats = (
        df.groupby(["customer", "merchant"])
        .agg(
            transaction_count=("fraud", "count"),
            fraudulent_transactions=("fraud", "sum")
        )
    )

    print("\n3. CUSTOMER-MERCHANT RELATIONSHIPS")
    print("-" * 70)

    print("Unique customer-merchant pairs:", len(pair_stats))

    print("\nMost frequent customer-merchant pairs:")

    print(
        pair_stats
        .sort_values("transaction_count", ascending=False)
        .head(10)
        .to_string()
    )

    # --------------------------------------------------
    # 6. SAVE BEHAVIOURAL REPORT
    # --------------------------------------------------

    report = f"""
CUSTOMER AND MERCHANT BEHAVIOURAL ANALYSIS
===========================================

CUSTOMER SUMMARY
----------------
Unique customers: {len(customer_stats)}
Customers with fraudulent transactions:
{(customer_stats["fraudulent_transactions"] > 0).sum()}

TOP CUSTOMERS BY TRANSACTION VOLUME
-----------------------------------
{customer_stats.sort_values("total_transactions", ascending=False).head(10).round(2).to_string()}

TOP CUSTOMERS BY FRAUD COUNT
----------------------------
{customer_stats.sort_values("fraudulent_transactions", ascending=False).head(10).round(2).to_string()}

MERCHANT SUMMARY
----------------
Unique merchants: {len(merchant_stats)}

MERCHANT FRAUD RATES
--------------------
{eligible_merchants.sort_values("fraud_rate", ascending=False).round(2).to_string()}

CUSTOMER-MERCHANT RELATIONSHIPS
------------------------------
Unique pairs: {len(pair_stats)}

TOP CUSTOMER-MERCHANT PAIRS
---------------------------
{pair_stats.sort_values("transaction_count", ascending=False).head(10).to_string()}

NOTE:
These are descriptive statistics calculated across the full dataset.
They are for exploration only, not yet valid historical prediction features.
"""

    report_file = REPORT_PATH / "behavioral_analysis_report.txt"

    report_file.write_text(
        report,
        encoding="utf-8"
    )

    print("\n4. OUTPUT FILES")
    print("-" * 70)

    print("Figures:")
    print("- customer_transaction_frequency.png")
    print("- merchant_fraud_rate.png")

    print("\nReport:", report_file)

    print("\nBEHAVIOURAL ANALYSIS COMPLETED.")


if __name__ == "__main__":
    run_behavioral_analysis()
