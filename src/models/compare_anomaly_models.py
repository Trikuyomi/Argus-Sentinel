
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
VALIDATION_SAMPLE_SIZE = 25_000

# Previously selected validation thresholds.
XGBOOST_THRESHOLD = 0.456

IF_METRICS_PATH = (
    REPORT_DIR / "isolation_forest_validation_metrics.csv"
)

LOF_METRICS_PATH = (
    REPORT_DIR / "lof_validation_metrics.csv"
)

OUTPUT_METRICS_PATH = (
    REPORT_DIR / "controlled_model_comparison.csv"
)

OUTPUT_PREDICTIONS_PATH = (
    REPORT_DIR / "controlled_model_predictions.csv"
)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

def load_validation_data():

    print("\nLOADING VALIDATION DATA")
    print("=" * 75)

    X_validation = load_npz(
        DATA_DIR / "X_validation_processed.npz"
    )

    y_validation = np.load(
        DATA_DIR / "y_validation.npy"
    )

    print(f"Full validation shape: {X_validation.shape}")
    print(f"Full target shape:     {y_validation.shape}")

    if X_validation.shape[0] != len(y_validation):
        raise ValueError(
            "Validation feature and target row counts differ."
        )

    # Recreate the exact stratified validation sample
    # used in the LOF experiment.
    X_sample, _, y_sample, _ = train_test_split(
        X_validation,
        y_validation,
        train_size=VALIDATION_SAMPLE_SIZE,
        stratify=y_validation,
        random_state=RANDOM_STATE
    )

    print(f"\nComparison sample shape: {X_sample.shape}")

    print("\nComparison sample class distribution:")
    print(
        pd.Series(y_sample)
        .value_counts()
        .sort_index()
    )

    return X_sample, y_sample


# ============================================================
# LOAD PREVIOUSLY SELECTED THRESHOLDS
# ============================================================

def load_thresholds():

    print("\nLOADING SELECTED VALIDATION THRESHOLDS")
    print("=" * 75)

    if_metrics = pd.read_csv(IF_METRICS_PATH)
    lof_metrics = pd.read_csv(LOF_METRICS_PATH)

    if_threshold = float(
        if_metrics.loc[0, "threshold"]
    )

    lof_threshold = float(
        lof_metrics.loc[0, "threshold"]
    )

    thresholds = {
        "XGBoost": XGBOOST_THRESHOLD,
        "Isolation Forest": if_threshold,
        "LOF": lof_threshold
    }

    for model_name, threshold in thresholds.items():
        print(f"{model_name}: {threshold:.6f}")

    return thresholds


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

def load_models():

    print("\nLOADING TRAINED MODELS")
    print("=" * 75)

    model_paths = {
        "XGBoost": MODEL_DIR / "xgboost_default.joblib",
        "Isolation Forest": MODEL_DIR / "isolation_forest.joblib",
        "LOF": MODEL_DIR / "lof_model.joblib"
    }

    models = {}

    for model_name, model_path in model_paths.items():

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        models[model_name] = joblib.load(model_path)

        print(f"{model_name}: loaded successfully")

    return models


# ============================================================
# GENERATE MODEL SCORES
# ============================================================

def generate_scores(models, X_sample):

    print("\nGENERATING SCORES ON IDENTICAL TRANSACTIONS")
    print("=" * 75)

    scores = {}

    # XGBoost: predicted fraud probability.
    scores["XGBoost"] = models[
        "XGBoost"
    ].predict_proba(X_sample)[:, 1]

    # Isolation Forest: reverse score so higher = more anomalous.
    scores["Isolation Forest"] = -models[
        "Isolation Forest"
    ].score_samples(X_sample)

    # LOF novelty mode: reverse score so higher = more anomalous.
    scores["LOF"] = -models[
        "LOF"
    ].score_samples(X_sample)

    for model_name, model_scores in scores.items():

        if not np.isfinite(model_scores).all():
            raise ValueError(
                f"{model_name} produced non-finite scores."
            )

        print(
            f"{model_name}: "
            f"min={model_scores.min():.6f}, "
            f"max={model_scores.max():.6f}"
        )

    return scores


# ============================================================
# EVALUATE MODELS
# ============================================================

def evaluate_models(
    y_true,
    scores,
    thresholds
):

    print("\nCONTROLLED MODEL COMPARISON")
    print("=" * 75)

    results = []
    prediction_columns = {
        "actual_fraud": y_true
    }

    for model_name, model_scores in scores.items():

        threshold = thresholds[model_name]

        predictions = (
            model_scores >= threshold
        ).astype(int)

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

        accuracy = accuracy_score(
            y_true,
            predictions
        )

        pr_auc = average_precision_score(
            y_true,
            model_scores
        )

        roc_auc = roc_auc_score(
            y_true,
            model_scores
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        ).ravel()

        specificity = tn / (tn + fp)
        fpr = fp / (fp + tn)

        results.append({
            "model": model_name,
            "validation_sample_size": len(y_true),
            "fraud_count": int(np.sum(y_true)),
            "threshold": threshold,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "specificity": specificity,
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "false_positive_rate": fpr,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp
        })

        prediction_columns[
            f"{model_name}_score"
        ] = model_scores

        prediction_columns[
            f"{model_name}_prediction"
        ] = predictions

        print(f"\n{model_name}")
        print("-" * 75)
        print(f"Threshold:   {threshold:.6f}")
        print(f"Precision:   {precision:.4f}")
        print(f"Recall:      {recall:.4f}")
        print(f"F1-score:    {f1:.4f}")
        print(f"PR-AUC:      {pr_auc:.4f}")
        print(f"ROC-AUC:     {roc_auc:.4f}")
        print(f"FPR:         {fpr:.4%}")
        print(f"TP: {tp:,} | FP: {fp:,}")
        print(f"FN: {fn:,} | TN: {tn:,}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="f1_score",
        ascending=False
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "rank",
        np.arange(1, len(results_df) + 1)
    )

    predictions_df = pd.DataFrame(
        prediction_columns
    )

    results_df.to_csv(
        OUTPUT_METRICS_PATH,
        index=False
    )

    predictions_df.to_csv(
        OUTPUT_PREDICTIONS_PATH,
        index=False
    )

    print("\nFINAL CONTROLLED LEADERBOARD")
    print("=" * 75)

    display_columns = [
        "rank",
        "model",
        "precision",
        "recall",
        "f1_score",
        "pr_auc",
        "roc_auc",
        "false_positive_rate"
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            formatters={
                "precision": "{:.4f}".format,
                "recall": "{:.4f}".format,
                "f1_score": "{:.4f}".format,
                "pr_auc": "{:.4f}".format,
                "roc_auc": "{:.4f}".format,
                "false_positive_rate": "{:.4%}".format
            }
        )
    )

    print("\nFILES SAVED")
    print("-" * 75)
    print(OUTPUT_METRICS_PATH)
    print(OUTPUT_PREDICTIONS_PATH)

    return results_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nCONTROLLED FRAUD MODEL COMPARISON")
    print("=" * 75)

    X_sample, y_sample = load_validation_data()

    thresholds = load_thresholds()

    models = load_models()

    scores = generate_scores(
        models,
        X_sample
    )

    evaluate_models(
        y_sample,
        scores,
        thresholds
    )

    print("\nCONTROLLED COMPARISON COMPLETED.")
    print("=" * 75)


if __name__ == "__main__":
    main()
