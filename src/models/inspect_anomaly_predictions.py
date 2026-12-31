
import pandas as pd

files = [
    "outputs/reports/fraud_risk_scored_validation.csv",
    "outputs/reports/isolation_forest_validation_predictions.csv"
]

for file_path in files:
    print("\n" + "=" * 80)
    print("FILE:", file_path)
    print("=" * 80)

    df = pd.read_csv(file_path)

    print("\nShape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))

    print("\nData types:")
    print(df.dtypes)
