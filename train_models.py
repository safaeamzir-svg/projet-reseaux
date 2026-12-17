from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from features import FEATURE_COLUMNS, build_features


def evaluate_predictions(name: str, y_true: np.ndarray, y_pred_anom: np.ndarray, fault_types: pd.Series) -> None:
    precision = precision_score(y_true, y_pred_anom, zero_division=0)
    recall = recall_score(y_true, y_pred_anom, zero_division=0)
    f1 = f1_score(y_true, y_pred_anom, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_anom, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print(f"\n=== {name} ===")
    print(f"Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f} | False Positive Rate: {fpr:.3f}")
    print(f"Confusion Matrix -> TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")

    # Recall per fault category
    eval_view = pd.DataFrame({"fault_type": fault_types, "y_true": y_true, "pred": y_pred_anom})
    fault_only = eval_view[eval_view["y_true"] == 1]
    if len(fault_only) > 0:
        print("Detection rate by fault_type:")
        for ftype, grp in fault_only.groupby("fault_type"):
            rate = grp["pred"].mean()
            print(f"  - {ftype:18s}: {rate:.1%} ({int(grp['pred'].sum())}/{len(grp)})")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    artifacts_dir = base_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(data_dir / "train_normal.csv")
    eval_raw = pd.read_csv(data_dir / "eval_scenarios.csv")

    train_feat = build_features(train_raw, window=10)
    eval_feat = build_features(eval_raw, window=10)

    X_train = train_feat[FEATURE_COLUMNS].to_numpy()
    X_eval = eval_feat[FEATURE_COLUMNS].to_numpy()
    y_eval = eval_feat["is_anomaly"].to_numpy().astype(int)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_eval_scaled = scaler.transform(X_eval)

    # 1. Isolation Forest (unsupervised baseline trained on normal rows)
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_train_scaled)
    # sklearn returns 1 for inliers, -1 for outliers -> convert to 1 for anomaly, 0 for normal
    iso_pred = np.where(iso.predict(X_eval_scaled) == -1, 1, 0)
    evaluate_predictions("IsolationForest", y_eval, iso_pred, eval_feat["fault_type"])

    # 2. One-Class SVM (RBF kernel)
    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.02)
    ocsvm.fit(X_train_scaled)
    ocsvm_pred = np.where(ocsvm.predict(X_eval_scaled) == -1, 1, 0)
    evaluate_predictions("OneClassSVM", y_eval, ocsvm_pred, eval_feat["fault_type"])

    # Save artifacts
    joblib.dump(scaler, artifacts_dir / "scaler.joblib")
    joblib.dump(iso, artifacts_dir / "isolation_forest.joblib")
    joblib.dump(ocsvm, artifacts_dir / "one_class_svm.joblib")
    print(f"\nSaved scaler and models to {artifacts_dir}")


if __name__ == "__main__":
    main()