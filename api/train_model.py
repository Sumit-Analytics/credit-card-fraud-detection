"""
train_model.py

Trains a final fraud-detection model on the full creditcard.csv dataset and
saves a single serialized pipeline (preprocessing + model) to disk for the
API service to load. Run this once before starting the API:

    python train_model.py --data creditcard.csv --out model_artifact.joblib
"""
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score, classification_report, precision_recall_curve, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]


def build_pipeline(scale_pos_weight: float) -> Pipeline:
    """Preprocessing (scale Amount & Time) + XGBoost, bundled as one pipeline
    so the API only ever has to call `.predict_proba(raw_dataframe)`."""
    preprocessor = ColumnTransformer(
        transformers=[("scale", StandardScaler(), ["Amount", "Time"])],
        remainder="passthrough",
    )
    # NOTE: ColumnTransformer with remainder="passthrough" reorders columns
    # (scaled cols first, then passthrough cols in original order). We rely
    # on this fixed order being consistent between train and inference since
    # both use the same fitted pipeline object.
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=3,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def find_threshold_for_recall(y_true, y_proba, target_recall=0.90):
    """Pick the highest-precision threshold that still hits the target recall."""
    prec, rec, thresholds = precision_recall_curve(y_true, y_proba)
    valid = np.where(rec[:-1] >= target_recall)[0]
    if len(valid) == 0:
        return 0.5
    best = valid[np.argmax(prec[:-1][valid])]
    return float(thresholds[best])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="creditcard.csv")
    parser.add_argument("--out", default="model_artifact.joblib")
    parser.add_argument("--target-recall", type=float, default=0.90,
                         help="Used to pick the default serving threshold saved with the model.")
    args = parser.parse_args()

    print(f"Loading {args.data} ...")
    df = pd.read_csv(args.data)
    missing = set(FEATURE_COLUMNS + ["Class"]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    X = df[FEATURE_COLUMNS]
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    pipeline = build_pipeline(scale_pos_weight)

    print("Training XGBoost pipeline ...")
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    print(f"Trained in {time.time() - t0:.1f}s")

    y_proba = pipeline.predict_proba(X_test)[:, 1]
    threshold = find_threshold_for_recall(y_test, y_proba, args.target_recall)
    y_pred = (y_proba >= threshold).astype(int)

    print("\n=== Held-out test performance ===")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"], digits=4))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print(f"PR-AUC : {average_precision_score(y_test, y_proba):.4f}")
    print(f"Serving threshold (target recall={args.target_recall}): {threshold:.4f}")

    artifact = {
        "pipeline": pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "threshold": threshold,
        "metrics": {
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
            "pr_auc": float(average_precision_score(y_test, y_proba)),
        },
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    joblib.dump(artifact, args.out)
    print(f"\nSaved model artifact -> {args.out}")

    # Also drop a small metadata file for quick reference (not required by the API)
    with open("model_metadata.json", "w") as f:
        json.dump({
            "threshold": threshold,
            "metrics": artifact["metrics"],
            "trained_at": artifact["trained_at"],
            "feature_columns": FEATURE_COLUMNS,
        }, f, indent=2)


if __name__ == "__main__":
    main()
