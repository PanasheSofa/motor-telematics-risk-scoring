from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def train_and_evaluate_sensor_model():
    data_path = Path("data/processed/sensor_features.csv")
    df = pd.read_csv(data_path)

    # Zero-indexed labels for LightGBM (0, 1, 2, 3)
    y = df["target_class"].values - 1
    class_names = ["Class 1 (Normal)", "Class 2 (Turn/Swerve)", "Class 3 (Aggressive)", "Class 4 (Accel/Brake)"]

    raw_baseline_cols = ["GyroX", "GyroY", "GyroZ", "AccX", "AccY", "AccZ"]
    engineered_cols = [c for c in df.columns if c not in ["target_class"] + raw_baseline_cols]

    X_raw = df[raw_baseline_cols]
    X_full = df[engineered_cols]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Baseline Model (Raw IMU only - Ablation Benchmark)
    rf_base = RandomForestClassifier(n_estimators=200, random_state=42)
    y_pred_base = cross_val_predict(rf_base, X_raw, y, cv=cv)
    base_f1 = f1_score(y, y_pred_base, average="macro")

    # 2. Proposed Context- & Pothole-Aware LightGBM Model
    lgbm = LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    y_pred_lgbm = cross_val_predict(lgbm, X_full, y, cv=cv)
    y_prob_lgbm = cross_val_predict(lgbm, X_full, y, cv=cv, method="predict_proba")

    lgbm_f1 = f1_score(y, y_pred_lgbm, average="macro")
    lgbm_auc = roc_auc_score(y, y_prob_lgbm, multi_class="ovr", average="macro")

    print("=== MODULE 1: ABLATION BENCHMARK (5-FOLD CV) ===")
    print(f"Baseline Random Forest (Raw IMU only)      -> Macro F1: {base_f1:.4f}")
    print(f"Proposed LightGBM (Smoothed + Pothole XAI) -> Macro F1: {lgbm_f1:.4f} | Macro AUC: {lgbm_auc:.4f}")
    print(f"Relative F1 Gain from Feature Engineering  -> +{(lgbm_f1 - base_f1) * 100:.2f}%\n")

    print("=== DETAILED CLASSIFICATION REPORT (PROPOSED MODEL) ===")
    print(classification_report(y, y_pred_lgbm, target_names=class_names))

    # Fit final model on full dataset and save artifact
    lgbm.fit(X_full, y)
    artifact_dir = Path("models_artifacts")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": lgbm, "features": engineered_cols, "classes": class_names}, artifact_dir / "sensor_lgbm.pkl")

    # Save Thesis Figures
    docs_dir = Path("thesis_docs")
    docs_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Confusion Matrix
    cm = confusion_matrix(y, y_pred_lgbm)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Sensor Driving Event Classification — Confusion Matrix (5-Fold CV)")
    plt.ylabel("True Driving Behavior")
    plt.xlabel("Predicted Driving Behavior")
    plt.tight_layout()
    plt.savefig(docs_dir / "fig1_sensor_confusion_matrix.png", dpi=300)
    plt.close()

    # Figure 2: Top 15 Engineered Feature Importances
    importances = pd.Series(lgbm.feature_importances_, index=engineered_cols).sort_values(ascending=True).tail(15)
    plt.figure(figsize=(9, 6))
    importances.plot(kind="barh", color="#1f77b4")
    plt.title("Top 15 Kinematic & Road-Shock Features (LightGBM Split Importance)")
    plt.xlabel("Feature Importance (Splits)")
    plt.tight_layout()
    plt.savefig(docs_dir / "fig2_sensor_feature_importance.png", dpi=300)
    plt.close()

    print("Saved model -> models_artifacts/sensor_lgbm.pkl")
    print("Saved thesis figures -> thesis_docs/fig1_sensor_confusion_matrix.png & fig2_sensor_feature_importance.png")


if __name__ == "__main__":
    train_and_evaluate_sensor_model()
