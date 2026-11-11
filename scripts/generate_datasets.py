"""
scripts/generate_datasets.py
============================
Generates 5 realistic, reproducible, CSV-based financial transaction datasets
for AuditTrace testing, demonstration, and evaluation.

Schema compatibility:
- PaySim-style core fields:
  step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
  nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud
- Engineered audit features (computed chronologically excluding current row):
  transaction_id, customer_id, merchant_id, timestamp,
  TransactionAmt, avg_amt_1h, avg_amt_24h, avg_amt_7d, max_amt_24h,
  txn_count_1h, txn_count_24h, txn_count_7d, amount_zscore_24h,
  velocity_risk, is_night_txn, is_fraud

Datasets created:
1. normal_transactions.csv (~800 records): Primarily legitimate transactions
2. high_value_anomalies.csv (~600 records): Sudden high-value spikes vs baseline
3. high_frequency_anomalies.csv (~700 records): Rapid transaction bursts / velocity spikes
4. night_transactions.csv (~600 records): Off-hours transactions with mixed patterns
5. mixed_fraud_scenarios.csv (~1000 records): Comprehensive fraud scenarios
"""

import os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "data" / "datasets"
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

START_TIME = datetime(2024, 1, 1, 0, 0, 0)
TXN_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]


def compute_chronological_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Computes rolling historical features across steps.
    Crucial: Excludes the current row from its own historical baseline
    using shift(1) prior to rolling calculations to prevent target leakage.
    Uses actual sample standard deviation for the Z-score calculation.
    """
    df = df_raw.sort_values(["step", "transaction_id"]).reset_index(drop=True).copy()

    # Calculate step-level aggregate statistics across the transaction stream
    step_agg = df.groupby("step").agg(
        step_count=("TransactionAmt", "count"),
        step_avg=("TransactionAmt", "mean"),
        step_max=("TransactionAmt", "max"),
        step_std=("TransactionAmt", "std"),
    ).reset_index().sort_values("step").set_index("step")

    # Shift by 1 to exclude current step from baseline
    shifted_count = step_agg["step_count"].shift(1)
    shifted_avg = step_agg["step_avg"].shift(1)
    shifted_max = step_agg["step_max"].shift(1)
    shifted_std = step_agg["step_std"].shift(1)

    # Rolling windows
    step_agg["r1_count"] = shifted_count.rolling(1, min_periods=1).sum()
    step_agg["r1_avg"] = shifted_avg.rolling(1, min_periods=1).mean()

    step_agg["r24_count"] = shifted_count.rolling(24, min_periods=1).sum()
    step_agg["r24_avg"] = shifted_avg.rolling(24, min_periods=1).mean()
    step_agg["r24_max"] = shifted_max.rolling(24, min_periods=1).max()
    step_agg["r24_std"] = shifted_std.rolling(24, min_periods=1).mean()

    step_agg["r7d_count"] = shifted_count.rolling(168, min_periods=1).sum()
    step_agg["r7d_avg"] = shifted_avg.rolling(168, min_periods=1).mean()

    step_agg = step_agg.reset_index()

    # Merge rolling aggregates back
    df = df.merge(
        step_agg[["step", "r1_count", "r1_avg", "r24_count", "r24_avg", "r24_max", "r24_std", "r7d_count", "r7d_avg"]],
        on="step",
        how="left"
    )

    df["txn_count_1h"] = df["r1_count"].fillna(1).astype(int)
    df["txn_count_24h"] = df["r24_count"].fillna(5).astype(int)
    df["txn_count_7d"] = df["r7d_count"].fillna(20).astype(int)

    df["avg_amt_1h"] = df["r1_avg"].fillna(df["TransactionAmt"])
    df["avg_amt_24h"] = df["r24_avg"].fillna(df["TransactionAmt"])
    df["avg_amt_7d"] = df["r7d_avg"].fillna(df["TransactionAmt"])
    df["max_amt_24h"] = df["r24_max"].fillna(df["TransactionAmt"])

    # Mathematically rigorous Z-score using historical standard deviation:
    # Z = (Current Amount - Historical Mean) / Historical StdDev
    # When StdDev is 0 or NaN, fallback to robust proxy or 0
    hist_std = df["r24_std"].fillna(0)
    std_safe = np.where(hist_std > 1.0, hist_std, df["avg_amt_24h"] * 0.35 + 1.0)
    
    df["amount_zscore_24h"] = np.where(
        std_safe > 0,
        (df["TransactionAmt"] - df["avg_amt_24h"]) / std_safe,
        0.0
    ).clip(-10.0, 15.0)

    # Balance drain ratio: (oldbalanceOrg - newbalanceOrig) / oldbalanceOrg
    balance_drain = np.where(
        df["oldbalanceOrg"] > 0,
        (df["oldbalanceOrg"] - df["newbalanceOrig"]) / (df["oldbalanceOrg"] + 1e-9),
        0.0
    ).clip(0.0, 1.0)

    # Velocity risk heuristic (range 0 to 1)
    q95_cnt = max(1.0, float(df["txn_count_24h"].quantile(0.95)))
    sys_busy = (df["txn_count_24h"] / q95_cnt).clip(0.0, 1.0)
    amt_spike = np.where(
        df["avg_amt_7d"] > 0,
        (df["TransactionAmt"] / (df["avg_amt_7d"] + 1e-9)).clip(0.0, 10.0) / 10.0,
        0.5
    )
    night_weight = df["is_night_txn"] * 0.15

    df["velocity_risk"] = (
        0.30 * sys_busy +
        0.35 * amt_spike +
        0.25 * balance_drain +
        0.10 * night_weight
    ).clip(0.0, 1.0).round(4)

    # Drop temporary rolling columns
    drop_cols = ["r1_count", "r1_avg", "r24_count", "r24_avg", "r24_max", "r24_std", "r7d_count", "r7d_avg"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    return df


def generate_normal_dataset(n_records: int = 800, seed: int = 42) -> pd.DataFrame:
    """Dataset 1: Primarily legitimate financial transactions."""
    np.random.seed(seed)
    records = []

    for i in range(n_records):
        txn_id = f"TXN_{100000 + i:06d}"
        step = int(1 + (i // 5))  # sequential time step
        timestamp = START_TIME + timedelta(hours=step, minutes=int(np.random.randint(0, 60)))
        hour = timestamp.hour
        is_night = 1 if (hour >= 22 or hour <= 5) else 0

        # Normal distributions
        txn_type = np.random.choice(
            ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"],
            p=[0.45, 0.20, 0.20, 0.10, 0.05]
        )
        amount = round(float(np.random.lognormal(mean=6.5, sigma=0.9)), 2) # median ~$665, range ~$50 - $15,000
        amount = max(10.0, min(amount, 45000.0))

        cust_id = f"C{np.random.randint(1000000, 9999999)}"
        dest_prefix = "M" if txn_type == "PAYMENT" else "C"
        merchant_id = f"{dest_prefix}{np.random.randint(1000000, 9999999)}"

        old_bal_orig = round(float(np.random.uniform(amount * 1.2, amount * 10 + 5000)), 2)
        new_bal_orig = round(max(0.0, old_bal_orig - amount), 2)

        old_bal_dest = round(float(np.random.uniform(500, 50000)), 2)
        new_bal_dest = round(old_bal_dest + (amount if dest_prefix == "C" else 0.0), 2)

        # Extremely low fraud rate (< 1.5%)
        is_fraud = 1 if (np.random.rand() < 0.012 and txn_type in ["TRANSFER", "CASH_OUT"]) else 0
        is_flagged = 1 if (amount > 200000 and is_fraud) else 0

        records.append({
            "step": step,
            "type": txn_type,
            "amount": amount,
            "TransactionAmt": amount,
            "nameOrig": cust_id,
            "customer_id": cust_id,
            "oldbalanceOrg": old_bal_orig,
            "newbalanceOrig": new_bal_orig,
            "nameDest": merchant_id,
            "merchant_id": merchant_id,
            "oldbalanceDest": old_bal_dest,
            "newbalanceDest": new_bal_dest,
            "isFraud": is_fraud,
            "is_fraud": is_fraud,
            "isFlaggedFraud": is_flagged,
            "transaction_id": txn_id,
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "is_night_txn": is_night,
        })

    raw_df = pd.DataFrame(records)
    return compute_chronological_features(raw_df)


def generate_high_value_dataset(n_records: int = 600, seed: int = 101) -> pd.DataFrame:
    """Dataset 2: High-Value Transaction Anomalies (large spikes vs 24h baseline)."""
    np.random.seed(seed)
    records = []

    for i in range(n_records):
        txn_id = f"TXN_{200000 + i:06d}"
        step = int(1 + (i // 4))
        timestamp = START_TIME + timedelta(hours=step, minutes=int(np.random.randint(0, 60)))
        hour = timestamp.hour
        is_night = 1 if (hour >= 22 or hour <= 5) else 0

        is_anomaly = (i % 7 == 0) or (np.random.rand() < 0.15)
        
        if is_anomaly:
            txn_type = np.random.choice(["TRANSFER", "CASH_OUT"], p=[0.6, 0.4])
            amount = round(float(np.random.uniform(250000, 1850000)), 2) # Large transfer
            is_fraud = 1 if np.random.rand() < 0.65 else 0
            old_bal_orig = amount if is_fraud else round(amount * np.random.uniform(1.05, 3.0), 2)
            new_bal_orig = 0.0 if is_fraud else round(old_bal_orig - amount, 2)
        else:
            txn_type = np.random.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"], p=[0.4, 0.25, 0.25, 0.1])
            amount = round(float(np.random.lognormal(mean=7.0, sigma=0.8)), 2)
            amount = max(50.0, min(amount, 35000.0))
            is_fraud = 0
            old_bal_orig = round(float(np.random.uniform(amount * 1.5, amount * 8 + 2000)), 2)
            new_bal_orig = round(max(0.0, old_bal_orig - amount), 2)

        cust_id = f"C{np.random.randint(1000000, 9999999)}"
        dest_prefix = "M" if txn_type == "PAYMENT" else "C"
        merchant_id = f"{dest_prefix}{np.random.randint(1000000, 9999999)}"

        old_bal_dest = round(float(np.random.uniform(1000, 60000)), 2)
        new_bal_dest = round(old_bal_dest + (amount if dest_prefix == "C" else 0.0), 2)
        is_flagged = 1 if (amount > 200000 and is_fraud) else 0

        records.append({
            "step": step,
            "type": txn_type,
            "amount": amount,
            "TransactionAmt": amount,
            "nameOrig": cust_id,
            "customer_id": cust_id,
            "oldbalanceOrg": old_bal_orig,
            "newbalanceOrig": new_bal_orig,
            "nameDest": merchant_id,
            "merchant_id": merchant_id,
            "oldbalanceDest": old_bal_dest,
            "newbalanceDest": new_bal_dest,
            "isFraud": is_fraud,
            "is_fraud": is_fraud,
            "isFlaggedFraud": is_flagged,
            "transaction_id": txn_id,
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "is_night_txn": is_night,
        })

    raw_df = pd.DataFrame(records)
    return compute_chronological_features(raw_df)


def generate_high_frequency_dataset(n_records: int = 700, seed: int = 202) -> pd.DataFrame:
    """Dataset 3: High-Frequency Transaction Anomalies (burst patterns)."""
    np.random.seed(seed)
    records = []
    step = 1

    i = 0
    while i < n_records:
        is_burst = (np.random.rand() < 0.20) and (i + 5 < n_records)
        burst_size = np.random.randint(4, 9) if is_burst else 1

        burst_orig = f"C{np.random.randint(1000000, 9999999)}"
        burst_is_fraud = 1 if (is_burst and np.random.rand() < 0.55) else 0

        for b in range(burst_size):
            if i >= n_records:
                break
            txn_id = f"TXN_{300000 + i:06d}"
            timestamp = START_TIME + timedelta(hours=step, minutes=int(b * (60 // max(burst_size, 1))))
            hour = timestamp.hour
            is_night = 1 if (hour >= 22 or hour <= 5) else 0

            txn_type = "TRANSFER" if is_burst else np.random.choice(TXN_TYPES, p=[0.4, 0.25, 0.2, 0.1, 0.05])
            amount = round(float(np.random.uniform(1500, 8500)), 2) if is_burst else round(float(np.random.lognormal(6.5, 0.8)), 2)
            
            cust_id = burst_orig if is_burst else f"C{np.random.randint(1000000, 9999999)}"
            merchant_id = f"C{np.random.randint(1000000, 9999999)}"

            old_bal = round(float(np.random.uniform(amount * 2, amount * 10 + 5000)), 2)
            new_bal = round(max(0.0, old_bal - amount), 2)
            old_dest = round(float(np.random.uniform(500, 20000)), 2)
            new_dest = round(old_dest + amount, 2)

            is_fraud = burst_is_fraud if is_burst else (1 if np.random.rand() < 0.02 else 0)

            records.append({
                "step": step,
                "type": txn_type,
                "amount": amount,
                "TransactionAmt": amount,
                "nameOrig": cust_id,
                "customer_id": cust_id,
                "oldbalanceOrg": old_bal,
                "newbalanceOrig": new_bal,
                "nameDest": merchant_id,
                "merchant_id": merchant_id,
                "oldbalanceDest": old_dest,
                "newbalanceDest": new_dest,
                "isFraud": is_fraud,
                "is_fraud": is_fraud,
                "isFlaggedFraud": 0,
                "transaction_id": txn_id,
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "is_night_txn": is_night,
            })
            i += 1

        step += 1

    raw_df = pd.DataFrame(records)
    return compute_chronological_features(raw_df)


def generate_night_dataset(n_records: int = 600, seed: int = 303) -> pd.DataFrame:
    """Dataset 4: Suspicious Night-Time Transactions (off-hours focus with both legit & fraud)."""
    np.random.seed(seed)
    records = []

    for i in range(n_records):
        txn_id = f"TXN_{400000 + i:06d}"
        day = i // 10
        # Bias steps toward night hours (22:00 to 05:00)
        night_hour = int(np.random.choice([22, 23, 0, 1, 2, 3, 4, 5, 6, 7]))
        timestamp = START_TIME + timedelta(days=day, hours=night_hour, minutes=int(np.random.randint(0, 60)))
        step = int((timestamp - START_TIME).total_seconds() // 3600) + 1
        is_night = 1 if (night_hour >= 22 or night_hour <= 5) else 0

        # High proportion of night transactions
        is_suspicious_night = (is_night == 1) and (np.random.rand() < 0.25)

        if is_suspicious_night:
            txn_type = np.random.choice(["TRANSFER", "CASH_OUT"], p=[0.7, 0.3])
            amount = round(float(np.random.uniform(45000, 320000)), 2)
            is_fraud = 1 if np.random.rand() < 0.70 else 0
            old_bal = amount if is_fraud else round(amount * 1.5, 2)
            new_bal = 0.0 if is_fraud else round(old_bal - amount, 2)
        else:
            # Legitimate night transactions (e.g. late night fuel, international online shopping, normal transfers)
            txn_type = np.random.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"], p=[0.5, 0.2, 0.2, 0.1])
            amount = round(float(np.random.lognormal(5.8, 0.9)), 2) # smaller night purchases
            amount = max(15.0, min(amount, 8500.0))
            is_fraud = 0
            old_bal = round(float(np.random.uniform(amount * 2, amount * 10 + 2000)), 2)
            new_bal = round(max(0.0, old_bal - amount), 2)

        cust_id = f"C{np.random.randint(1000000, 9999999)}"
        dest_prefix = "M" if txn_type == "PAYMENT" else "C"
        merchant_id = f"{dest_prefix}{np.random.randint(1000000, 9999999)}"

        old_dest = round(float(np.random.uniform(500, 30000)), 2)
        new_dest = round(old_dest + (amount if dest_prefix == "C" else 0.0), 2)
        is_flagged = 1 if (amount > 200000 and is_fraud) else 0

        records.append({
            "step": step,
            "type": txn_type,
            "amount": amount,
            "TransactionAmt": amount,
            "nameOrig": cust_id,
            "customer_id": cust_id,
            "oldbalanceOrg": old_bal,
            "newbalanceOrig": new_bal,
            "nameDest": merchant_id,
            "merchant_id": merchant_id,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "isFraud": is_fraud,
            "is_fraud": is_fraud,
            "isFlaggedFraud": is_flagged,
            "transaction_id": txn_id,
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "is_night_txn": is_night,
        })

    raw_df = pd.DataFrame(records)
    return compute_chronological_features(raw_df)


def generate_mixed_dataset(n_records: int = 1000, seed: int = 404) -> pd.DataFrame:
    """Dataset 5: Comprehensive mixed fraud scenarios combining amount, velocity, balance drain."""
    np.random.seed(seed)
    records = []

    for i in range(n_records):
        txn_id = f"TXN_{500000 + i:06d}"
        step = int(1 + (i // 3))
        timestamp = START_TIME + timedelta(hours=step, minutes=int(np.random.randint(0, 60)))
        hour = timestamp.hour
        is_night = 1 if (hour >= 22 or hour <= 5) else 0

        scenario_choice = np.random.choice(["NORMAL", "HIGH_VAL", "RAPID_DRAIN", "NIGHT_FRAUD"], p=[0.82, 0.06, 0.06, 0.06])

        if scenario_choice == "NORMAL":
            txn_type = np.random.choice(TXN_TYPES, p=[0.45, 0.20, 0.20, 0.10, 0.05])
            amount = round(float(np.random.lognormal(6.6, 0.85)), 2)
            amount = max(15.0, min(amount, 25000.0))
            is_fraud = 0
            old_bal = round(float(np.random.uniform(amount * 1.5, amount * 10 + 3000)), 2)
            new_bal = round(max(0.0, old_bal - amount), 2)
        elif scenario_choice == "HIGH_VAL":
            txn_type = "TRANSFER"
            amount = round(float(np.random.uniform(180000, 750000)), 2)
            is_fraud = 1
            old_bal = amount
            new_bal = 0.0
        elif scenario_choice == "RAPID_DRAIN":
            txn_type = "CASH_OUT"
            amount = round(float(np.random.uniform(80000, 350000)), 2)
            is_fraud = 1
            old_bal = amount
            new_bal = 0.0
        else: # NIGHT_FRAUD
            txn_type = np.random.choice(["TRANSFER", "CASH_OUT"])
            amount = round(float(np.random.uniform(50000, 220000)), 2)
            is_fraud = 1
            old_bal = round(amount * 1.1, 2)
            new_bal = round(old_bal - amount, 2)

        cust_id = f"C{np.random.randint(1000000, 9999999)}"
        dest_prefix = "M" if txn_type == "PAYMENT" else "C"
        merchant_id = f"{dest_prefix}{np.random.randint(1000000, 9999999)}"

        old_dest = round(float(np.random.uniform(1000, 50000)), 2)
        new_dest = round(old_dest + (amount if dest_prefix == "C" else 0.0), 2)
        is_flagged = 1 if (amount > 200000 and is_fraud) else 0

        records.append({
            "step": step,
            "type": txn_type,
            "amount": amount,
            "TransactionAmt": amount,
            "nameOrig": cust_id,
            "customer_id": cust_id,
            "oldbalanceOrg": old_bal,
            "newbalanceOrig": new_bal,
            "nameDest": merchant_id,
            "merchant_id": merchant_id,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "isFraud": is_fraud,
            "is_fraud": is_fraud,
            "isFlaggedFraud": is_flagged,
            "transaction_id": txn_id,
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "is_night_txn": is_night,
        })

    raw_df = pd.DataFrame(records)
    return compute_chronological_features(raw_df)


def generate_all_datasets():
    datasets = {
        "normal_transactions.csv": ("Dataset 1: Normal Financial Transactions", generate_normal_dataset(800)),
        "high_value_anomalies.csv": ("Dataset 2: High-Value Transaction Anomalies", generate_high_value_dataset(600)),
        "high_frequency_anomalies.csv": ("Dataset 3: High-Frequency Transaction Anomalies", generate_high_frequency_dataset(700)),
        "night_transactions.csv": ("Dataset 4: Suspicious Night-Time Transactions", generate_night_dataset(600)),
        "mixed_fraud_scenarios.csv": ("Dataset 5: Mixed Financial Fraud Scenarios", generate_mixed_dataset(1000)),
    }

    readme_lines = [
        "# AuditTrace Evaluation & Investigation Datasets",
        "",
        "This directory contains five reproducible, CSV-based financial transaction datasets",
        "synthesized specifically for the AuditTrace financial fraud detection and compliance platform.",
        "",
        "## Schema Compatibility",
        "Each dataset provides full dual compatibility with PaySim schema headers and the engineered AuditTrace features:",
        "",
        "| Column | Type | Description |",
        "|---|---|---|",
        "| `transaction_id` | string | Unique primary transaction reference (`TXN_XXXXXX`) |",
        "| `customer_id` / `nameOrig` | string | Originator account identifier |",
        "| `merchant_id` / `nameDest` | string | Counterparty / Destination account identifier |",
        "| `timestamp` | string | ISO timestamp of the transaction |",
        "| `step` | integer | PaySim-compatible chronological hourly step |",
        "| `type` | string | Transaction category (`PAYMENT`, `TRANSFER`, `CASH_OUT`, `DEBIT`, `CASH_IN`) |",
        "| `TransactionAmt` / `amount` | float | Transaction currency amount (USD) |",
        "| `oldbalanceOrg` | float | Originator balance prior to transaction |",
        "| `newbalanceOrig` | float | Originator balance following transaction |",
        "| `oldbalanceDest` | float | Recipient balance prior to transaction |",
        "| `newbalanceDest` | float | Recipient balance following transaction |",
        "| `avg_amt_1h` | float | Rolling average amount in preceding 1 hour |",
        "| `avg_amt_24h` | float | Rolling average amount in preceding 24 hours |",
        "| `avg_amt_7d` | float | Rolling average amount in preceding 7 days |",
        "| `max_amt_24h` | float | Rolling maximum transaction amount in preceding 24 hours |",
        "| `txn_count_1h` | integer | Transaction count in preceding 1 hour |",
        "| `txn_count_24h` | integer | Transaction count in preceding 24 hours |",
        "| `txn_count_7d` | integer | Transaction count in preceding 7 days |",
        "| `amount_zscore_24h` | float | Rigorous statistical Z-score: `(Amount - Mean_24h) / Std_24h` |",
        "| `velocity_risk` | float | Multi-signal velocity composite score [0.0, 1.0] |",
        "| `is_night_txn` | integer | 1 if hour in [22:00 .. 05:59], else 0 |",
        "| `is_fraud` / `isFraud` | integer | Ground-truth fraud label (1 = Fraud, 0 = Legitimate) |",
        "| `isFlaggedFraud` | integer | Regulatory threshold flag (transfers > $200k) |",
        "",
        "## Feature Engineering Methodology & Leakage Prevention",
        "1. **Exclusion of Current Transaction**: All historical rolling metrics (`avg_amt_*`, `txn_count_*`, `max_amt_*`, `std_*`) are computed by shifting historical time-series prior to window calculation (`shift(1)`). The evaluated transaction never contaminates its own baseline.",
        "2. **Rigorous Statistical Z-Score**: Evaluated as `(Amount - Historical_Mean) / Historical_StdDev`. Zero-variance edge cases use robust scaling to avoid division by zero.",
        "3. **Inference Target Isolation**: Ground-truth `is_fraud` is preserved for evaluation but strictly excluded from feature inputs passed to the XGBoost inference model.",
        "",
        "## Dataset Catalog",
        "",
    ]

    for filename, (desc, df) in datasets.items():
        filepath = DATASETS_DIR / filename
        df.to_csv(filepath, index=False)
        fraud_cnt = int(df["is_fraud"].sum())
        total_cnt = len(df)
        fraud_pct = (fraud_cnt / total_cnt) * 100.0
        
        print(f"Generated {filename}: {total_cnt} records, {fraud_cnt} fraud ({fraud_pct:.2f}%)")
        
        readme_lines.extend([
            f"### `{filename}`",
            f"- **Title**: {desc}",
            f"- **Records**: {total_cnt:,}",
            f"- **Fraud Count**: {fraud_cnt:,} ({fraud_pct:.2f}%)",
            f"- **File Size**: ~{os.path.getsize(filepath) / 1024:.1f} KB",
            f"- **Purpose**: Evaluates model performance on {desc.lower()}.",
            ""
        ])

    readme_path = DATASETS_DIR / "README.md"
    readme_path.write_text("\n".join(readme_lines), encoding="utf-8")
    print(f"\nWritten documentation to {readme_path}")


if __name__ == "__main__":
    generate_all_datasets()
