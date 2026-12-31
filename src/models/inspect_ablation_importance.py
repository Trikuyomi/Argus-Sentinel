
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

FILES = {
    "Random Forest - All Features":
        "ablation_random_forest_all_features_importance.csv",

    "Random Forest - Without Category":
        "ablation_random_forest_without_category_importance.csv",

    "XGBoost - All Features":
        "ablation_xgboost_all_features_importance.csv",

    "XGBoost - Without Category":
        "ablation_xgboost_without_category_importance.csv"
}

for model_name, filename in FILES.items():

    path = REPORT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    df = df.sort_values(
        "importance",
        ascending=False
    )

    print("\n" + "=" * 75)
    print(model_name.upper())
    print("=" * 75)

    print(
        df.head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # Show the combined importance of historical behavioural features.
    behavioural_mask = df["feature"].str.contains(
        "previous|amount_vs",
        case=False,
        regex=True
    )

    behavioural_importance = df.loc[
        behavioural_mask,
        "importance"
    ].sum()

    print(
        f"\nCombined historical behavioural feature importance: "
        f"{behavioural_importance:.4f}"
    )
