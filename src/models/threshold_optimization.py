
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. MODEL PREDICTION FILES
# --------------------------------------------------

PREDICTION_FILES = {
    "Logistic Regression Default":
        "logistic_regression_default_validation_predictions.csv",

    "Logistic Regression Balanced":
        "logistic_regression_balanced_validation_predictions.csv",

    "Random Forest Default":
        "random_forest_default_validation_predictions.csv",

    "Random Forest Balanced":
        "random_forest_balanced_validation_predictions.csv",

    "XGBoost Default":
        "xgboost_default_validation_predictions.csv",

    "XGBoost Balanced":
        "xgboost_balanced_validation_predictions.csv"
}


# --------------------------------------------------
# 3. THRESHOLD CONFIGURATION
# --------------------------------------------------

THRESHOLDS = np.round(
    np.arange(0.01, 1.00, 0.01),
    2
)

THRESHOLDS = np.unique(
    np.append(THRESHOLDS, 0.50)
)

MINIMUM_RECALL = 0.90

MAXIMUM_FALSE_POSITIVE_RATE = 0.001


# --------------------------------------------------
# 4. LOAD VALIDATION PREDICTIONS
# --------------------------------------------------

def load_predictions():

    print("\nLOADING VALIDATION PREDICTIONS")
    print("=" * 75)

    predictions = {}

    for model_name, filename in PREDICTION_FILES.items():

        file_path = REPORT_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Prediction file not found: {file_path}"
            )

        df = pd.read_csv(file_path)

        required_columns = [
            "actual_fraud",
            "fraud_probability"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"{filename} is missing columns: "
                f"{missing_columns}"
            )

        if df[required_columns].isnull().any().any():
            raise ValueError(
                f"{filename} contains missing values."
            )

        y_true = df["actual_fraud"].to_numpy()
        probabilities = df["fraud_probability"].to_numpy()

        if not np.isin(y_true, [0, 1]).all():
            raise ValueError(
                f"{filename} contains invalid target labels."
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"{filename} contains non-finite probabilities."
            )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError(
                f"{filename} contains probabilities outside [0, 1]."
            )

        predictions[model_name] = {
            "y_true": y_true,
            "probabilities": probabilities
        }

        print(
            f"{model_name}: "
            f"{len(df):,} predictions loaded."
        )

    return predictions


# --------------------------------------------------
# 5. CALCULATE METRICS AT A THRESHOLD
# --------------------------------------------------

def calculate_metrics(
    y_true,
    probabilities,
    threshold
):

    y_pred = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": false_positive_rate,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


# --------------------------------------------------
# 6. EVALUATE ALL THRESHOLDS
# --------------------------------------------------

def evaluate_thresholds(predictions):

    print("\nEVALUATING CLASSIFICATION THRESHOLDS")
    print("=" * 75)

    all_results = []

    for model_name, data in predictions.items():

        print(f"\nEvaluating: {model_name}")

        y_true = data["y_true"]
        probabilities = data["probabilities"]

        for threshold in THRESHOLDS:

            metrics = calculate_metrics(
                y_true,
                probabilities,
                threshold
            )

            metrics["model"] = model_name

            all_results.append(metrics)

        print(
            f"Evaluated {len(THRESHOLDS)} thresholds."
        )

    results_df = pd.DataFrame(all_results)

    return results_df


# --------------------------------------------------
# 7. SELECT OPERATING THRESHOLDS
# --------------------------------------------------

def select_operating_thresholds(results_df):

    print("\nSELECTING OPERATING THRESHOLDS")
    print("=" * 75)

    selected_results = []

    for model_name in PREDICTION_FILES:

        model_results = results_df[
            results_df["model"] == model_name
        ].copy()

        # Strategy 1: Maximum F1-score.
        best_f1 = model_results.sort_values(
            by=["f1_score", "precision", "recall"],
            ascending=False
        ).iloc[0]

        selected_results.append({
            "model": model_name,
            "strategy": "Best F1",
            **best_f1.drop(
                labels=["model"]
            ).to_dict()
        })

        # Strategy 2: Minimum recall of 90%,
        # with maximum precision among qualifying thresholds.
        high_recall_candidates = model_results[
            model_results["recall"] >= MINIMUM_RECALL
        ]

        if not high_recall_candidates.empty:

            best_high_recall = high_recall_candidates.sort_values(
                by=["precision", "f1_score", "false_positive_rate"],
                ascending=[False, False, True]
            ).iloc[0]

            selected_results.append({
                "model": model_name,
                "strategy": "Recall >= 90%",
                **best_high_recall.drop(
                    labels=["model"]
                ).to_dict()
            })

        else:

            print(
                f"{model_name}: No threshold achieved "
                f"90% recall."
            )

        # Strategy 3: Maximum recall while maintaining
        # false-positive rate <= 0.10%.
        low_fpr_candidates = model_results[
            model_results["false_positive_rate"]
            <= MAXIMUM_FALSE_POSITIVE_RATE
        ]

        if not low_fpr_candidates.empty:

            best_low_fpr = low_fpr_candidates.sort_values(
                by=["recall", "precision", "f1_score"],
                ascending=False
            ).iloc[0]

            selected_results.append({
                "model": model_name,
                "strategy": "FPR <= 0.10%",
                **best_low_fpr.drop(
                    labels=["model"]
                ).to_dict()
            })

        else:

            print(
                f"{model_name}: No threshold achieved "
                f"FPR <= 0.10%."
            )

    selected_df = pd.DataFrame(selected_results)

    return selected_df


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

def display_results(selected_df):

    print("\nOPTIMISED THRESHOLD RESULTS")
    print("=" * 110)

    display_columns = [
        "model",
        "strategy",
        "threshold",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "true_positives",
        "false_positives",
        "false_negatives"
    ]

    print(
        selected_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

def save_results(
    results_df,
    selected_df
):

    print("\nSAVING THRESHOLD RESULTS")
    print("=" * 75)

    threshold_path = (
        REPORT_DIR / "all_threshold_evaluation_results.csv"
    )

    selected_path = (
        REPORT_DIR / "optimised_threshold_results.csv"
    )

    results_df.to_csv(
        threshold_path,
        index=False
    )

    selected_df.to_csv(
        selected_path,
        index=False
    )

    print(
        f"All threshold results saved: "
        f"{threshold_path.name}"
    )

    print(
        f"Selected operating points saved: "
        f"{selected_path.name}"
    )


# --------------------------------------------------
# 10. MAIN EXECUTION
# --------------------------------------------------

def main():

    predictions = load_predictions()

    results_df = evaluate_thresholds(
        predictions
    )

    selected_df = select_operating_thresholds(
        results_df
    )

    display_results(
        selected_df
    )

    save_results(
        results_df,
        selected_df
    )

    print("\nTHRESHOLD OPTIMISATION COMPLETED.")
    print("Only validation predictions were used.")


if __name__ == "__main__":
    main()
