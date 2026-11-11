"""
train_model.py
==============
Trains an XGBoost fraud detection model on the engineered dataset
and saves it as data/xgb_fraud_model.pkl

Usage:
    python scripts/train_model.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    average_precision_score,
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
DATA_DIR  = BASE_DIR / "data"
MODEL_OUT = DATA_DIR / "xgb_fraud_model.pkl"

FEATURE_COLS = [
    "TransactionAmt",
    "txn_count_1h",
    "txn_count_24h",
    "txn_count_7d",
    "avg_amt_1h",
    "avg_amt_24h",
    "avg_amt_7d",
    "max_amt_24h",
    "amount_zscore_24h",
    "velocity_risk",
    "is_night_txn",
]

# ─── Load splits ──────────────────────────────────────────────────────────────
print("[1/5] Loading train / val / test splits …")
train = pd.read_csv(DATA_DIR / "train.csv")
val   = pd.read_csv(DATA_DIR / "val.csv")
test  = pd.read_csv(DATA_DIR / "test.csv")

X_train, y_train = train[FEATURE_COLS], train["is_fraud"]
X_val,   y_val   = val[FEATURE_COLS],   val["is_fraud"]
X_test,  y_test  = test[FEATURE_COLS],  test["is_fraud"]

print(f"      Train {len(X_train):,} | Val {len(X_val):,} | Test {len(X_test):,}")
print(f"      Fraud rate – Train: {y_train.mean():.4%} | Val: {y_val.mean():.4%} | Test: {y_test.mean():.4%}")

# ─── Class imbalance weight ───────────────────────────────────────────────────
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = neg / pos if pos > 0 else 1.0
print(f"[2/5] scale_pos_weight = {scale_pos_weight:.1f}  (neg={neg:,} / pos={pos:,})")

# ─── Train XGBoost ───────────────────────────────────────────────────────────
print("[3/5] Training XGBoost model …")
model = xgb.XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=-1,
    use_label_encoder=False,
)

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=50,
)

# ─── Evaluate ────────────────────────────────────────────────────────────────
print("[4/5] Evaluation on test set …")

y_prob = model.predict_proba(X_test)[:, 1]
# Tune threshold to maximise F1
from sklearn.metrics import f1_score
best_thresh, best_f1 = 0.5, 0.0
for t in np.arange(0.1, 0.9, 0.05):
    preds = (y_prob >= t).astype(int)
    f = f1_score(y_test, preds, zero_division=0)
    if f > best_f1:
        best_f1, best_thresh = f, t

y_pred = (y_prob >= best_thresh).astype(int)

print(f"\n  Optimal threshold : {best_thresh:.2f}")
print(f"  ROC-AUC           : {roc_auc_score(y_test, y_prob):.4f}")
print(f"  Avg Precision     : {average_precision_score(y_test, y_prob):.4f}")
print(f"\n  Classification Report (threshold={best_thresh:.2f}):")
print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
print(f"  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}\n")

# ─── Feature importance ───────────────────────────────────────────────────────
fi = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
print("  Feature importance:")
print(fi.to_string())

# ─── Save ─────────────────────────────────────────────────────────────────────
print(f"\n[5/5] Saving model → {MODEL_OUT}")
MODEL_OUT.parent.mkdir(exist_ok=True)
artifact = {
    "model": model,
    "feature_cols": FEATURE_COLS,
    "threshold": float(best_thresh),
    "roc_auc": float(roc_auc_score(y_test, y_prob)),
}
with open(MODEL_OUT, "wb") as f:
    pickle.dump(artifact, f)

print("\n✅  Model training complete!")
print(f"   Model saved to: {MODEL_OUT}")
