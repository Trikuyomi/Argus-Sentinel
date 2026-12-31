
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.neighbors import LocalOutlierFactor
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

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

# LOF is computationally expensive on large datasets.
# Use a reproducible reference sample.
TRAIN_SAMPLE_SIZE = 10_000

# Use a stratified validation sample to preserve fraud prevalence.
VALIDATION_SAMPLE_SIZE = 25_000

N_NEIGHBORS = 35

MODEL_PATH = MODEL_DIR / "lof_model.joblib"

VALIDATION_METRICS_PATH = (
    REPORT_DIR / "lof_validation_metrics.csv"
)

VALIDATION_PREDICTIONS_PATH = (
    REPORT_DIR / "lof_validation_predictions.csv"
)

THRESHOLD_RESULTS_PATH = (
    REPORT_DIR / "lof_threshold_evaluation.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING PREPROCESSED DATA")
    print("=" * 75)

    X_train = load_npz(
        DATA_DIR / "X_train_processed.npz"
    )

    X_validation = load_npz(
        DATA_DIR / "X_validation_processed.npz"
    )

    y_validation = np.load(
        DATA_DIR / "y_validation.npy"
    )

    print(f"Full training shape:   {X_train.shape}")
    print(f"Full validation shape: {X_validation.shape}")
    print(f"Validation target:     {y_validation.shape}")

    if X_train.shape[1] != X_validation.shape[1]:
        raise ValueError(
            "Training and validation feature dimensions differ."
        )

    if X_validation.shape[0] != len(y_validation):
        raise ValueError(
            "Validation feature and target row counts differ."
        )

    print("\nFull validation class distribution:")
    print(
        pd.Series(y_validation)
        .value_counts()
        .sort_index()
    )

    return X_train, X_validation, y_validation


# ============================================================
# CREATE REPRODUCIBLE SAMPLES
# ============================================================

def create_samples(
    X_train,
    X_validation,
    y_validation
):

    print("\nCREATING COMPUTATIONALLY MANAGEABLE SAMPLES")
    print("=" * 75)

    rng = np.random.default_rng(RANDOM_STATE)

    train_indices = rng.choice(
        X_train.shape[0],
        size=min(TRAIN_SAMPLE_SIZE, X_train.shape[0]),
        replace=False
    )

    X_train_sample = X_train[train_indices]

    X_validation_sample, _, y_validation_sample, _ = (
        train_test_split(
            X_validation,
            y_validation,
            train_size=min(
                VALIDATION_SAMPLE_SIZE,
                X_validation.shape[0]
            ),
            stratify=y_validation,
            random_state=RANDOM_STATE
        )
    )

    print(
        f"LOF reference training sample: "
        f"{X_train_sample.shape}"
    )

    print(
        f"LOF validation sample:         "
        f"{X_validation_sample.shape}"
    )

    print("\nSampled validation class distribution:")

    print(
        pd.Series(y_validation_sample)
        .value_counts()
        .sort_index()
    )

    return (
        X_train_sample,
        X_validation_sample,
        y_validation_sample
    )


# ============================================================
# TRAIN LOCAL OUTLIER FACTOR
# ============================================================

def train_model(X_train_sample):

    print("\nTRAINING LOCAL OUTLIER FACTOR")
    print("=" * 75)

    model = LocalOutlierFactor(
        n_neighbors=N_NEIGHBORS,
        algorithm="brute",
        metric="euclidean",
        contamination="auto",
        novelty=True,
        n_jobs=-1
    )

    print("Model configuration:")
    print(model)

    print("\nFitting LOF on reference training sample...")

    # No fraud labels are supplied during training.
    model.fit(X_train_sample)

    print("\nTraining completed.")

    joblib.dump(model, MODEL_PATH)

    print(f"Model saved: {MODEL_PATH}")

    return model


# ============================================================
# GENERATE ANOMALY SCORES
# ============================================================

def generate_anomaly_scores(
    model,
    X_validation_sample
):

    print("\nGENERATING LOF VALIDATION SCORES")
    print("=" * 75)

    # In novelty mode, score_samples evaluates unseen observations.
    # Lower original scores indicate more anomalous observations.
    # Reverse the sign so higher scores mean more anomalous.

    anomaly_scores = -model.score_samples(
        X_validation_sample
    )

    if not np.isfinite(anomaly_scores).all():
        raise ValueError(
            "LOF anomaly scores contain non-finite values."
        )

    print(
        f"Minimum anomaly score: "
        f"{anomaly_scores.min():.6f}"
    )

    print(
        f"Maximum anomaly score: "
        f"{anomaly_scores.max():.6f}"
    )

    print(
        f"Mean anomaly score:    "
        f"{anomaly_scores.mean():.6f}"
    )

    print(
        f"Median anomaly score:  "
        f"{np.median(anomaly_scores):.6f}"
    )

    return anomaly_scores


# ============================================================
# OPTIMIZE VALIDATION THRESHOLD
# ============================================================

def optimize_threshold(
    y_true,
    anomaly_scores
):

    print("\nOPTIMIZING LOF VALIDATION THRESHOLD")
    print("=" * 75)

    quantiles = np.linspace(
        0.50,
        0.999,
        1000
    )

    thresholds = np.unique(
        np.quantile(
            anomaly_scores,
            quantiles
        )
    )

    results = []

    for threshold in thresholds:

        predictions = (
            anomaly_scores >= threshold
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

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        ).ravel()

        fpr = fp / (fp + tn)

        results.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "false_positive_rate": fpr,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn
        })

    results_df = pd.DataFrame(results)

    best_result = results_df.loc[
        results_df["f1_score"].idxmax()
    ]

    print("\nBEST LOF VALIDATION THRESHOLD")
    print("-" * 75)

    print(
        f"Threshold:  "
        f"{best_result['threshold']:.6f}"
    )

    print(
        f"Precision:  "
        f"{best_result['precision']:.4f}"
    )

    print(
        f"Recall:     "
        f"{best_result['recall']:.4f}"
    )

    print(
        f"F1-score:   "
        f"{best_result['f1_score']:.4f}"
    )

    print(
        f"FPR:        "
        f"{best_result['false_positive_rate']:.6f}"
    )

    results_df.to_csv(
        THRESHOLD_RESULTS_PATH,
        index=False
    )

    return best_result


# ============================================================
# EVALUATE VALIDATION PERFORMANCE
# ============================================================

def evaluate_model(
    y_true,
    anomaly_scores,
    threshold
):

    print("\nLOF VALIDATION RESULTS")
    print("=" * 75)

    predictions = (
        anomaly_scores >= threshold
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
        anomaly_scores
    )

    roc_auc = roc_auc_score(
        y_true,
        anomaly_scores
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp)
    fpr = fp / (fp + tn)

    print(f"Threshold:   {threshold:.6f}")

    print("\nCLASSIFICATION METRICS")
    print("-" * 75)

    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"F1-score:    {f1:.4f}")
    print(f"Specificity: {specificity:.4f}")

    print("\nRANKING METRICS")
    print("-" * 75)

    print(f"PR-AUC:      {pr_auc:.4f}")
    print(f"ROC-AUC:     {roc_auc:.4f}")

    print("\nCONFUSION MATRIX COUNTS")
    print("-" * 75)

    print(f"True Negatives:  {tn:,}")
    print(f"False Positives: {fp:,}")
    print(f"False Negatives: {fn:,}")
    print(f"True Positives:  {tp:,}")

    print(f"\nFalse Positive Rate: {fpr:.4%}")

    metrics = {
        "model": "Local Outlier Factor",
        "reference_training_sample_size": TRAIN_SAMPLE_SIZE,
        "validation_sample_size": len(y_true),
        "n_neighbors": N_NEIGHBORS,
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
    }

    pd.DataFrame([metrics]).to_csv(
        VALIDATION_METRICS_PATH,
        index=False
    )

    predictions_df = pd.DataFrame({
        "actual_fraud": y_true,
        "anomaly_score": anomaly_scores,
        "predicted_fraud": predictions
    })

    predictions_df.to_csv(
        VALIDATION_PREDICTIONS_PATH,
        index=False
    )

    print("\nFILES SAVED")
    print("-" * 75)

    print(VALIDATION_METRICS_PATH)
    print(VALIDATION_PREDICTIONS_PATH)
    print(THRESHOLD_RESULTS_PATH)

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nLOCAL OUTLIER FACTOR FRAUD DETECTION")
    print("=" * 75)

    X_train, X_validation, y_validation = load_data()

    (
        X_train_sample,
        X_validation_sample,
        y_validation_sample
    ) = create_samples(
        X_train,
        X_validation,
        y_validation
    )

    model = train_model(
        X_train_sample
    )

    anomaly_scores = generate_anomaly_scores(
        model,
        X_validation_sample
    )

    best_result = optimize_threshold(
        y_validation_sample,
        anomaly_scores
    )

    evaluate_model(
        y_validation_sample,
        anomaly_scores,
        best_result["threshold"]
    )

    print("\nLOF EXPERIMENT COMPLETED.")
    print("=" * 75)


if __name__ == "__main__":
    main()
