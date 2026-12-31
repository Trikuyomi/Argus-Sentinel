
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

CANDIDATES = {
    "Random Forest Default": {
        "file": "random_forest_default_validation_predictions.csv",
        "center": 0.380
    },

    "XGBoost Default": {
        "file": "xgboost_default_validation_predictions.csv",
        "center": 0.450
    },

    "XGBoost Balanced": {
        "file": "xgboost_balanced_validation_predictions.csv",
        "center": 0.950
    }
}

# Refine from center - 0.02 to center + 0.02.
REFINEMENT_RANGE = 0.020
THRESHOLD_STEP = 0.001


# ============================================================
# 3. LOAD AND VALIDATE PREDICTIONS
# ============================================================

def find_column(df, possible_names, description):

    for name in possible_names:
        if name in df.columns:
            return name

    raise ValueError(
        f"Could not find {description} column. "
        f"Available columns: {list(df.columns)}"
    )


def load_predictions(model_name, filename):

    path = REPORT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {path}"
        )

    df = pd.read_csv(path)

    actual_column = find_column(
        df,
        ["actual_fraud", "actual", "y_true", "fraud"],
        "actual target"
    )

    probability_column = find_column(
        df,
        [
            "fraud_probability",
            "probability",
            "probabilities",
            "y_probability",
            "y_prob",
            "prediction_probability"
        ],
        "fraud probability"
    )

    y_true = df[actual_column].to_numpy()
    y_probability = df[probability_column].to_numpy()

    if len(y_true) != len(y_probability):
        raise ValueError(
            f"{model_name}: Actual and probability lengths differ."
        )

    if len(y_true) == 0:
        raise ValueError(
            f"{model_name}: Empty prediction file."
        )

    if pd.isna(y_true).any() or pd.isna(y_probability).any():
        raise ValueError(
            f"{model_name}: Missing values found."
        )

    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError(
            f"{model_name}: Target must contain only 0 and 1."
        )

    if not np.isfinite(y_probability).all():
        raise ValueError(
            f"{model_name}: Non-finite probabilities found."
        )

    if (
        (y_probability < 0).any()
        or (y_probability > 1).any()
    ):
        raise ValueError(
            f"{model_name}: Probabilities must be between 0 and 1."
        )

    if len(np.unique(y_true)) != 2:
        raise ValueError(
            f"{model_name}: Both target classes are required."
        )

    print(
        f"{model_name}: {len(df):,} validation predictions loaded."
    )

    return y_true.astype(int), y_probability.astype(float)


# ============================================================
# 4. EVALUATE A THRESHOLD
# ============================================================

def evaluate_threshold(
    model_name,
    threshold,
    y_true,
    y_probability
):

    predictions = (
        y_probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    return {
        "model": model_name,
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn)
    }


# ============================================================
# 5. REFINE THRESHOLDS
# ============================================================

def refine_model_threshold(
    model_name,
    center,
    y_true,
    y_probability
):

    lower = max(
        0.001,
        center - REFINEMENT_RANGE
    )

    upper = min(
        0.999,
        center + REFINEMENT_RANGE
    )

    thresholds = np.round(
        np.arange(
            lower,
            upper + THRESHOLD_STEP / 2,
            THRESHOLD_STEP
        ),
        3
    )

    print(f"\n{model_name}")
    print("-" * 75)
    print(f"Previous best-F1 threshold: {center:.3f}")
    print(f"Refinement range: {lower:.3f} to {upper:.3f}")
    print(f"Thresholds evaluated: {len(thresholds)}")

    results = []

    for threshold in thresholds:

        result = evaluate_threshold(
            model_name,
            threshold,
            y_true,
            y_probability
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    # Highest F1, then precision, then recall.
    best_result = results_df.sort_values(
        by=[
            "f1_score",
            "precision",
            "recall"
        ],
        ascending=[
            False,
            False,
            False
        ]
    ).iloc[0]

    # Check if best result is at a boundary.
    at_boundary = (
        np.isclose(best_result["threshold"], lower)
        or np.isclose(best_result["threshold"], upper)
    )

    print("\nBest refined operating point:")
    print(f"Threshold: {best_result['threshold']:.3f}")
    print(f"Precision: {best_result['precision']:.4f}")
    print(f"Recall:    {best_result['recall']:.4f}")
    print(f"F1-score:  {best_result['f1_score']:.4f}")
    print(
        f"FPR:       "
        f"{best_result['false_positive_rate']:.4%}"
    )

    print(
        f"TP: {int(best_result['true_positives']):,} | "
        f"FP: {int(best_result['false_positives']):,} | "
        f"FN: {int(best_result['false_negatives']):,} | "
        f"TN: {int(best_result['true_negatives']):,}"
    )

    if at_boundary:
        print(
            "\nWARNING: Best threshold is at the refinement "
            "boundary. The search range may need to be expanded."
        )

    return results_df, best_result.to_dict(), at_boundary


# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("\nLOADING VALIDATION PREDICTIONS")
    print("=" * 75)

    all_results = []
    selected_results = []

    for model_name, config in CANDIDATES.items():

        y_true, y_probability = load_predictions(
            model_name,
            config["file"]
        )

        results_df, best_result, at_boundary = (
            refine_model_threshold(
                model_name,
                config["center"],
                y_true,
                y_probability
            )
        )

        results_df["previous_best_f1_threshold"] = (
            config["center"]
        )

        results_df["best_at_boundary"] = at_boundary

        best_result["previous_best_f1_threshold"] = (
            config["center"]
        )

        best_result["best_at_boundary"] = at_boundary

        all_results.append(results_df)
        selected_results.append(best_result)

    # ========================================================
    # 7. SAVE RESULTS
    # ========================================================

    all_results_df = pd.concat(
        all_results,
        ignore_index=True
    )

    selected_results_df = pd.DataFrame(
        selected_results
    )

    all_path = (
        REPORT_DIR / "refined_threshold_evaluation.csv"
    )

    selected_path = (
        REPORT_DIR / "refined_threshold_comparison.csv"
    )

    all_results_df.to_csv(
        all_path,
        index=False
    )

    selected_results_df.to_csv(
        selected_path,
        index=False
    )

    # ========================================================
    # 8. DISPLAY FINAL COMPARISON
    # ========================================================

    print("\n\nREFINED THRESHOLD COMPARISON")
    print("=" * 115)

    display_columns = [
        "model",
        "previous_best_f1_threshold",
        "threshold",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "true_positives",
        "false_positives",
        "false_negatives",
        "best_at_boundary"
    ]

    print(
        selected_results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nFILES SAVED")
    print("=" * 75)
    print(all_path)
    print(selected_path)

    print("\nTHRESHOLD REFINEMENT COMPLETED.")


if __name__ == "__main__":
    main()
