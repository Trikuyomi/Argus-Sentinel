import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.database.connection import engine


INPUT_PATH = (
    "outputs/reports/anomaly_candidate_historical_context.csv"
)

CUSTOMER_ID = "C375144053"
MERCHANT_ID = "M1535107174"
LIVE_TEST_ID = "ANOMALY_LIVE_001"

df = pd.read_csv(INPUT_PATH)

if len(df) != 1574:
    raise ValueError(f"Expected 1574 rows, found {len(df)}")

records = df.to_dict(orient="records")

insert_query = text("""
    INSERT INTO transactions (
        transaction_id,
        customer_id,
        merchant_id,
        step,
        amount,
        age,
        gender,
        category
    )
    VALUES (
        :transaction_id,
        :customer_id,
        :merchant_id,
        :step,
        :amount,
        :age,
        :gender,
        :category
    )
""")

count_query = text("""
    SELECT COUNT(*)
    FROM transactions
    WHERE customer_id = :customer_id
      AND merchant_id = :merchant_id
      AND step < 125
""")

try:
    with engine.begin() as connection:

        # Recheck that the test context is still clean.
        customer_count = connection.execute(
            text("""
                SELECT COUNT(*) FROM transactions
                WHERE customer_id = :customer_id AND step < 125
            """),
            {"customer_id": CUSTOMER_ID}
        ).scalar_one()

        merchant_count = connection.execute(
            text("""
                SELECT COUNT(*) FROM transactions
                WHERE merchant_id = :merchant_id AND step < 125
            """),
            {"merchant_id": MERCHANT_ID}
        ).scalar_one()

        context_id_count = connection.execute(
            text("""
                SELECT COUNT(*) FROM transactions
                WHERE transaction_id LIKE 'ANOMALY_CTX%'
            """)
        ).scalar_one()

        live_id_count = connection.execute(
            text("""
                SELECT COUNT(*) FROM transactions
                WHERE transaction_id = :transaction_id
            """),
            {"transaction_id": LIVE_TEST_ID}
        ).scalar_one()

        if any([
            customer_count,
            merchant_count,
            context_id_count,
            live_id_count
        ]):
            raise RuntimeError(
                "Database is no longer clean. Insert cancelled."
            )

        # Insert all historical records atomically.
        connection.execute(insert_query, records)

        # Verify inserted history inside the same transaction.
        customer_count = connection.execute(
            text("""
                SELECT COUNT(*) FROM transactions
                WHERE customer_id = :customer_id AND step < 125
            """),
            {"customer_id": CUSTOMER_ID}
        ).scalar_one()

        merchant_count = connection.execute(
            text("""
                SELECT COUNT(*) FROM transactions
                WHERE merchant_id = :merchant_id AND step < 125
            """),
            {"merchant_id": MERCHANT_ID}
        ).scalar_one()

        pair_count = connection.execute(
            count_query,
            {
                "customer_id": CUSTOMER_ID,
                "merchant_id": MERCHANT_ID
            }
        ).scalar_one()

        context_count = connection.execute(
            text("""
                SELECT COUNT(*) FROM transactions
                WHERE transaction_id LIKE 'ANOMALY_CTX%'
            """)
        ).scalar_one()

        print("\nDATABASE INSERT VERIFICATION")
        print("=" * 65)
        print("Customer history:", customer_count)
        print("Merchant history:", merchant_count)
        print("Customer-merchant history:", pair_count)
        print("Temporary context records:", context_count)

        assert customer_count == 45
        assert merchant_count == 1530
        assert pair_count == 1
        assert context_count == 1574

    print("\nHISTORICAL CONTEXT INSERTED SUCCESSFULLY")
    print("Transaction committed.")

except Exception:
    print("\nINSERT FAILED. Database transaction rolled back.")
    raise
