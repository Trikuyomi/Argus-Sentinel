
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD MODEL COMPARISON FILES
# --------------------------------------------------

def load_comparison_files():

    print("\nLOADING SUPERVISED MODEL RESULTS")
    print("=" * 70)

    comparison_files = {
        "Logistic Regression": (
            "logistic_regression_comparison.csv"
        ),
        "Random Forest": (
            "random_forest_comparison.csv"
        ),
        "XGBoost": (
            "xgboost_comparison.csv"
        )
    }

    all_results = []

    for algorithm, filename in comparison_files.items():

        file_path = REPORT_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Comparison file not found: {file_path}"
            )

        df = pd.read_csv(file_path)

        df["algorithm"] = algorithm

        all_results.append(df)

        print(
            f"{algorithm}: {len(df)} model results loaded."
        )

    combined_df = pd.concat(
        all_results,
        ignore_index=True
    )

    return combined_df


# --------------------------------------------------
# 3. VALIDATE COMBINED RESULTS
# --------------------------------------------------

def validate_results(df):

    print("\nVALIDATING RESULTS")
    print("=" * 70)

    required_columns = [
        "algorithm",
        "model",
        "precision",
        "recall",
        "f1_score",
        "pr_auc",
        "roc_auc",
        "false_positive_rate"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if len(df) != 6:
        raise ValueError(
            f"Expected 6 model results, found {len(df)}."
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Combined results contain missing metric values."
        )

    print("All required columns present.")
    print("All six model results loaded.")
    print("No missing evaluation metrics.")


# --------------------------------------------------
# 4. CREATE MODEL LEADERBOARD
# --------------------------------------------------

def create_leaderboard(df):

    print("\nSUPERVISED MODEL LEADERBOARD")
    print("=" * 100)

    leaderboard = df[
        [
            "algorithm",
            "model",
            "precision",
            "recall",
            "f1_score",
            "pr_auc",
            "roc_auc",
            "false_positive_rate"
        ]
    ].copy()

    leaderboard["model_name"] = (
        leaderboard["algorithm"]
        + " "
        + leaderboard["model"].str.title()
    )

    leaderboard = leaderboard[
        [
            "model_name",
            "precision",
            "recall",
            "f1_score",
            "pr_auc",
            "roc_auc",
            "false_positive_rate"
        ]
    ]

    leaderboard = leaderboard.sort_values(
        by=["f1_score", "pr_auc"],
        ascending=False
    ).reset_index(drop=True)

    leaderboard.insert(
        0,
        "rank",
        range(1, len(leaderboard) + 1)
    )

    print(
        leaderboard.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    return leaderboard


# --------------------------------------------------
# 5. SAVE COMBINED RESULTS
# --------------------------------------------------

def save_results(df, leaderboard):

    print("\nSAVING COMBINED RESULTS")
    print("=" * 70)

    combined_path = (
        REPORT_DIR
        / "all_supervised_model_results.csv"
    )

    leaderboard_path = (
        REPORT_DIR
        / "supervised_model_leaderboard.csv"
    )

    df.to_csv(
        combined_path,
        index=False
    )

    leaderboard.to_csv(
        leaderboard_path,
        index=False
    )

    print(
        f"Detailed results saved: {combined_path.name}"
    )

    print(
        f"Leaderboard saved: {leaderboard_path.name}"
    )


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

def main():

    combined_df = load_comparison_files()

    validate_results(combined_df)

    leaderboard = create_leaderboard(
        combined_df
    )

    save_results(
        combined_df,
        leaderboard
    )

    print("\nSUPERVISED MODEL COMPARISON COMPLETED.")


if __name__ == "__main__":
    main()
