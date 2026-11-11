"""
build_dataset.py  — Correct approach for PaySim1
=================================================

KEY INSIGHT: PaySim1 has 6.3M rows with ~6.3M UNIQUE customers (avg 1 txn/customer).
Per-customer rolling windows are meaningless here (always zero).

CORRECT APPROACH:
  - Use GLOBAL time-step rolling windows (across ALL transactions at each step)
  - Use TRANSACTION-LEVEL features (amount, type, balance change patterns)
  - Derive behavioral patterns from account-level signals within the row itself

Features engineered:
  TransactionAmt        - raw amount
  txn_count_1h          - # transactions system-wide in this step (step window)
  txn_count_24h         - # transactions system-wide in last 24 steps
  txn_count_7d          - # transactions system-wide in last 168 steps
  avg_amt_1h            - avg amount system-wide in last 1 step
  avg_amt_24h           - avg amount system-wide in last 24 steps
  avg_amt_7d            - avg amount system-wide in last 168 steps
  max_amt_24h           - max amount system-wide in last 24 steps
  amount_zscore_24h     - z-score of this txn vs step's 24h avg
  velocity_risk         - composite: balance_drain + amount_spike + night flag
  is_night_txn          - 1 if 22:00–05:59

This is a sensible and fast approach for this dataset structure.

Runtime: ~2–4 min on a standard laptop.
"""

import time
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV  = BASE_DIR / "PS_20174392719_1491204439457_log.csv"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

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

t0 = time.time()

# ─── 1. Load ──────────────────────────────────────────────────────────────────
print("[1/6] Loading raw CSV …", flush=True)
df = pd.read_csv(RAW_CSV)
print(f"      {len(df):,} rows | Fraud: {df['isFraud'].sum():,} ({df['isFraud'].mean()*100:.3f}%)")
print(f"      Unique customers: {df['nameOrig'].nunique():,}")
print(f"      Step range: {df['step'].min()} – {df['step'].max()}")

# ─── 2. Rename & prep ─────────────────────────────────────────────────────────
print("[2/6] Renaming & preparing columns …", flush=True)
df = df.rename(columns={
    "nameOrig": "customer_id",
    "nameDest": "merchant_id",
    "amount":   "TransactionAmt",
    "isFraud":  "is_fraud",
})

SIM_START = pd.Timestamp("2024-01-01 00:00:00")
df["timestamp"] = SIM_START + pd.to_timedelta(df["step"] - 1, unit="h")
df["is_night_txn"] = ((df["timestamp"].dt.hour >= 22) | (df["timestamp"].dt.hour <= 5)).astype(np.int8)

# Balance drain ratio: how much of the balance was emptied
df["balance_drain"] = np.where(
    df["oldbalanceOrg"] > 0,
    (df["oldbalanceOrg"] - df["newbalanceOrig"]) / (df["oldbalanceOrg"] + 1e-9),
    0.0,
).clip(0, 1)

# ─── 3. Step-level aggregates (system-wide rolling) ───────────────────────────
print("[3/6] Computing step-level aggregate statistics …", flush=True)

# Aggregate per step (all transactions in that hour)
step_agg = df.groupby("step").agg(
    step_count=("TransactionAmt", "count"),
    step_avg   =("TransactionAmt", "mean"),
    step_max   =("TransactionAmt", "max"),
).reset_index()

# Sort by step for rolling
step_agg = step_agg.sort_values("step").reset_index(drop=True)
step_agg = step_agg.set_index("step")

# Rolling windows on step index (1 step = 1 hour)
# FIX: shift(1) BEFORE rolling so the current row is excluded from its own baseline.
# This prevents data leakage — a transaction must not influence its own historical stats.
def step_roll(series, window, func):
    shifted = series.shift(1)  # exclude current row
    return shifted.rolling(window=window, min_periods=1).agg(func)

print("      1h window …",   flush=True)
step_agg["r1_count"]  = step_roll(step_agg["step_count"], 1,   "sum")
step_agg["r1_avg"]    = step_roll(step_agg["step_avg"],   1,   "mean")

print("      24h window …",  flush=True)
step_agg["r24_count"] = step_roll(step_agg["step_count"], 24,  "sum")
step_agg["r24_avg"]   = step_roll(step_agg["step_avg"],   24,  "mean")
step_agg["r24_max"]   = step_roll(step_agg["step_max"],   24,  "max")
# FIX: compute actual historical std for proper z-score calculation
step_agg["r24_std"]   = step_roll(step_agg["step_avg"],   24,  "std")

print("      7d window …",   flush=True)
step_agg["r7d_count"] = step_roll(step_agg["step_count"], 168, "sum")
step_agg["r7d_avg"]   = step_roll(step_agg["step_avg"],   168, "mean")

step_agg = step_agg.reset_index()

# ─── 4. Merge step aggregates back to transaction level ───────────────────────
print("[4/6] Merging step aggregates onto transactions …", flush=True)
df = df.merge(step_agg[["step","r1_count","r1_avg","r24_count","r24_avg","r24_max","r24_std","r7d_count","r7d_avg"]],
              on="step", how="left")

# Map to target feature names
df["txn_count_1h"]  = df["r1_count"].fillna(0).astype(np.int32)
df["txn_count_24h"] = df["r24_count"].fillna(0).astype(np.int32)
df["txn_count_7d"]  = df["r7d_count"].fillna(0).astype(np.int32)
df["avg_amt_1h"]    = df["r1_avg"].fillna(0)
df["avg_amt_24h"]   = df["r24_avg"].fillna(0)
df["avg_amt_7d"]    = df["r7d_avg"].fillna(0)
df["max_amt_24h"]   = df["r24_max"].fillna(0)

# ─── 5. Derived features ──────────────────────────────────────────────────────
print("[5/6] Computing derived features …", flush=True)

# FIX: Z-score uses actual historical standard deviation.
# Z = (amount - historical_mean) / historical_std
# When std is zero/NaN (zero variance or insufficient history), z-score defaults to 0.
hist_std = df["r24_std"].fillna(0)
df["amount_zscore_24h"] = np.where(
    hist_std > 0,
    (df["TransactionAmt"] - df["avg_amt_24h"]) / hist_std,
    0.0,
).clip(-10, 10)

# Velocity risk: composite signal
# Components:
#   - System velocity: how busy is the network right now (normalised 24h count)
#   - Amount spike: how much larger is this txn vs recent average
#   - Balance drain: did originator empty their account?
#   - Night flag: extra weight
sys_busy    = (df["txn_count_24h"] / df["txn_count_24h"].quantile(0.95).clip(1)).clip(0, 1)
amt_spike   = np.where(
    df["avg_amt_7d"] > 0,
    (df["TransactionAmt"] / (df["avg_amt_7d"] + 1e-9)).clip(0, 10) / 10.0,
    0.5,
)
drain_w     = df["balance_drain"]
night_w     = df["is_night_txn"] * 0.1

df["velocity_risk"] = (
    0.35 * sys_busy +
    0.35 * amt_spike +
    0.20 * drain_w +
    0.10 * night_w
).clip(0, 1).astype(np.float32)

# ─── 6. Final save ────────────────────────────────────────────────────────────
print("[6/6] Saving engineered dataset …", flush=True)

final_cols = ["customer_id", "merchant_id", "timestamp"] + FEATURE_COLS + ["is_fraud"]
df_final = df[final_cols].copy()
df_final[FEATURE_COLS] = df_final[FEATURE_COLS].fillna(0)

# Time-ordered split (NO random shuffle → prevents temporal leakage)
df_final = df_final.sort_values("timestamp").reset_index(drop=True)

out_path = DATA_DIR / "fraud_dataset.csv"
df_final.to_csv(out_path, index=False)
print(f"      fraud_dataset.csv → {len(df_final):,} rows", flush=True)

N       = len(df_final)
n_train = int(N * 0.70)
n_val   = int(N * 0.15)

for name, split in [
    ("train", df_final.iloc[:n_train]),
    ("val",   df_final.iloc[n_train : n_train + n_val]),
    ("test",  df_final.iloc[n_train + n_val :]),
]:
    split.to_csv(DATA_DIR / f"{name}.csv", index=False)
    n_fraud = split["is_fraud"].sum()
    print(f"      {name:5s}.csv → {len(split):,} rows | fraud: {n_fraud:,} ({n_fraud/len(split)*100:.3f}%)")

print(f"\n✅  Dataset build complete in {time.time()-t0:.1f}s")
print(f"   Output directory: {DATA_DIR}")
