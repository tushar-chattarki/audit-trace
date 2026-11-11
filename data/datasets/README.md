# AuditTrace Evaluation & Investigation Datasets

This directory contains five reproducible, CSV-based financial transaction datasets
synthesized specifically for the AuditTrace financial fraud detection and compliance platform.

## Schema Compatibility
Each dataset provides full dual compatibility with PaySim schema headers and the engineered AuditTrace features:

| Column | Type | Description |
|---|---|---|
| `transaction_id` | string | Unique primary transaction reference (`TXN_XXXXXX`) |
| `customer_id` / `nameOrig` | string | Originator account identifier |
| `merchant_id` / `nameDest` | string | Counterparty / Destination account identifier |
| `timestamp` | string | ISO timestamp of the transaction |
| `step` | integer | PaySim-compatible chronological hourly step |
| `type` | string | Transaction category (`PAYMENT`, `TRANSFER`, `CASH_OUT`, `DEBIT`, `CASH_IN`) |
| `TransactionAmt` / `amount` | float | Transaction currency amount (USD) |
| `oldbalanceOrg` | float | Originator balance prior to transaction |
| `newbalanceOrig` | float | Originator balance following transaction |
| `oldbalanceDest` | float | Recipient balance prior to transaction |
| `newbalanceDest` | float | Recipient balance following transaction |
| `avg_amt_1h` | float | Rolling average amount in preceding 1 hour |
| `avg_amt_24h` | float | Rolling average amount in preceding 24 hours |
| `avg_amt_7d` | float | Rolling average amount in preceding 7 days |
| `max_amt_24h` | float | Rolling maximum transaction amount in preceding 24 hours |
| `txn_count_1h` | integer | Transaction count in preceding 1 hour |
| `txn_count_24h` | integer | Transaction count in preceding 24 hours |
| `txn_count_7d` | integer | Transaction count in preceding 7 days |
| `amount_zscore_24h` | float | Rigorous statistical Z-score: `(Amount - Mean_24h) / Std_24h` |
| `velocity_risk` | float | Multi-signal velocity composite score [0.0, 1.0] |
| `is_night_txn` | integer | 1 if hour in [22:00 .. 05:59], else 0 |
| `is_fraud` / `isFraud` | integer | Ground-truth fraud label (1 = Fraud, 0 = Legitimate) |
| `isFlaggedFraud` | integer | Regulatory threshold flag (transfers > $200k) |

## Feature Engineering Methodology & Leakage Prevention
1. **Exclusion of Current Transaction**: All historical rolling metrics (`avg_amt_*`, `txn_count_*`, `max_amt_*`, `std_*`) are computed by shifting historical time-series prior to window calculation (`shift(1)`). The evaluated transaction never contaminates its own baseline.
2. **Rigorous Statistical Z-Score**: Evaluated as `(Amount - Historical_Mean) / Historical_StdDev`. Zero-variance edge cases use robust scaling to avoid division by zero.
3. **Inference Target Isolation**: Ground-truth `is_fraud` is preserved for evaluation but strictly excluded from feature inputs passed to the XGBoost inference model.

## Dataset Catalog

### `normal_transactions.csv`
- **Title**: Dataset 1: Normal Financial Transactions
- **Records**: 800
- **Fraud Count**: 5 (0.62%)
- **File Size**: ~176.3 KB
- **Purpose**: Evaluates model performance on dataset 1: normal financial transactions.

### `high_value_anomalies.csv`
- **Title**: Dataset 2: High-Value Transaction Anomalies
- **Records**: 600
- **Fraud Count**: 103 (17.17%)
- **File Size**: ~136.7 KB
- **Purpose**: Evaluates model performance on dataset 2: high-value transaction anomalies.

### `high_frequency_anomalies.csv`
- **Title**: Dataset 3: High-Frequency Transaction Anomalies
- **Records**: 700
- **Fraud Count**: 279 (39.86%)
- **File Size**: ~154.9 KB
- **Purpose**: Evaluates model performance on dataset 3: high-frequency transaction anomalies.

### `night_transactions.csv`
- **Title**: Dataset 4: Suspicious Night-Time Transactions
- **Records**: 600
- **Fraud Count**: 72 (12.00%)
- **File Size**: ~132.8 KB
- **Purpose**: Evaluates model performance on dataset 4: suspicious night-time transactions.

### `mixed_fraud_scenarios.csv`
- **Title**: Dataset 5: Mixed Financial Fraud Scenarios
- **Records**: 1,000
- **Fraud Count**: 172 (17.20%)
- **File Size**: ~229.6 KB
- **Purpose**: Evaluates model performance on dataset 5: mixed financial fraud scenarios.
