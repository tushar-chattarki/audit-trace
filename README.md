# AuditTrace: Explainable Financial Transaction Anomaly Detection & Tamper-Evident Audit Trail

An enterprise-grade, data-driven financial surveillance and compliance platform integrating supervised machine learning, deterministic auditor agent evidence reconstruction, grounded compliance report generation, and cryptographic SHA-256 hash chaining.

---

## Key Capabilities & Architectural Highlights

1. **Dataset-Driven Investigation**: Replaces manual sliders and numeric inputs with real dataset ingestion (5 purpose-built financial scenarios plus custom CSV upload), previewing real records and extracting live historical feature vectors.
2. **Unified Automated Pipeline**: Single-click end-to-end execution across all 5 stages (**Stage 1: Detect & Score → Stage 2: Auditor Agent → Stage 3: Grounded Report → Stage 4: SHA-256 Seal → Stage 5: Integrity Verification**), with synchronized Investigation ID and Transaction ID traceability.
3. **Mathematically Rigorous Z-Scores**: True historical standard deviation evaluation: `Z = (Current Amount - Historical Mean) / Historical StdDev`, with robust edge-case handling for zero variance and missing history.
4. **Token-Optimized LLM Integration**: Grounded compliance reports powered by Gemini API with strict token budgets, compact structured evidence payloads, and deterministic fallback caching.
5. **Cryptographic SHA-256 Tamper Detection**: Deterministic canonical JSON serialization linking audit blocks to a genesis anchor. Real ledger remains isolated and protected during live interactive tamper simulations.
6. **Empirical Model Evaluation**: Real-time metric calculation (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix) directly from evaluation datasets without hardcoded claims.
7. **Human-in-the-Loop Governance**: Compliance officers can review, approve (false positive), escalate (SAR), or reject/freeze accounts with immutable ledger sealing.

---

## System Architecture

```mermaid
flowchart TD
    A["Data Ingestion<br/>5 Enterprise Datasets / Custom CSV"] --> B["Investigation Context<br/>Synchronized INV_ID & TXN_ID"]
    B --> C["Stage 1: XGBoost Classifier<br/>Estimated Risk Probability & Risk Tier"]
    C --> D["Stage 2: Deterministic Auditor Agent<br/>7 Independent Mathematical Rules"]
    D --> E["Stage 3: Grounded Compliance Report<br/>Token-Efficient Gemini / Bank-Grade Template"]
    E --> F["Stage 4: SHA-256 Chain Sealing<br/>Canonical JSON + Previous Hash Link"]
    F --> G["Stage 5: Cryptographic Verification<br/>Continuity, Hash Integrity, Head Anchor"]
    G --> H["Unified Executive Dashboard<br/>Telemetry, Batch Surveillance, Human Adjudication"]
```

---

## Dataset Catalog (`data/datasets/`)

AuditTrace provides five reproducible, realistic transaction datasets adhering to the PaySim financial schema with chronological feature engineering:

| Dataset | Records | Description & Topology |
|---|---|---|
| **`normal_transactions.csv`** | 800 | Primarily legitimate payments and transfers (<1% fraud rate), normal balances and diurnal timings. |
| **`high_value_anomalies.csv`** | 600 | Large sudden transfers significantly exceeding historical 24h baseline averages (~17% fraud rate). |
| **`high_frequency_anomalies.csv`** | 700 | Rapid transaction bursts (high `txn_count_1h` from same originator) (~40% fraud rate). |
| **`night_transactions.csv`** | 600 | Transactions executed between 22:00 and 05:59, separating benign night purchases from off-hours fraud (~12% fraud rate). |
| **`mixed_fraud_scenarios.csv`** | 1,000 | Multi-signal fraud combining balance drain, high velocity, and large spikes with legitimate transactions (~17% fraud rate). |

---

## Feature Vector Schema (11 Model Features)

| Feature | Type | Description |
|---|---|---|
| `TransactionAmt` | `float` | Transaction amount in USD |
| `txn_count_1h` | `int` | Hourly transaction frequency burst count |
| `txn_count_24h` | `int` | Daily network activity transaction count |
| `txn_count_7d` | `int` | Weekly transaction activity count |
| `avg_amt_1h` | `float` | Rolling average transaction amount in preceding 1 hour |
| `avg_amt_24h` | `float` | Rolling average transaction amount in preceding 24 hours |
| `avg_amt_7d` | `float` | Rolling average transaction amount in preceding 7 days |
| `max_amt_24h` | `float` | Rolling peak transaction amount in preceding 24 hours |
| `amount_zscore_24h` | `float` | Statistical Z-score: `(Amount - Mean_24h) / Std_24h` |
| `velocity_risk` | `float` | Multi-signal velocity composite score `[0.0, 1.0]` |
| `is_night_txn` | `int` | 1 if timestamp is between 22:00 and 05:59, else 0 |

---

## Run AuditTrace v3 locally

The checkout includes a trained XGBoost model and five sample datasets. Use Python 3.12 and run the commands from the repository root.

### 1. Install dependencies

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Start the API and dashboard

Open two terminals in the repository root. In each terminal, use the virtual environment's Python. On Windows, replace `python` in each command with `.\.venv\Scripts\python.exe`. On macOS or Linux, activate the environment in each terminal.

Start FastAPI in the first terminal:

```bash
python -m uvicorn api.detection_agent:app --host 127.0.0.1 --port 8000
```

Start Streamlit in the second terminal:

```bash
python -m streamlit run dashboard/app_streamlit.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

- [AuditTrace dashboard](http://127.0.0.1:8501/)
- [FastAPI documentation](http://127.0.0.1:8000/docs)

The dashboard opens with the high-value transfers sample loaded. Select a transaction and choose **Run investigation**, or use **Change data source** to load another sample or upload a CSV.

The `run.py` launcher expects processed training data or the original PaySim CSV. Use the two commands above to launch a fresh checkout with the bundled model. To rebuild the training data and model, place `PS_20174392719_1491204439457_log.csv` in the repository root and run `python run.py --retrain`.

### 3. Run the test suite

```bash
python -m pytest tests/test_audittrace.py -v
```

The integration test appends a record to the local audit ledger. Run it in a disposable checkout if you need to preserve that ledger.

---

## Directory Structure

```
audit-trace-major-project/
├── api/
│   ├── detection_agent.py      # FastAPI REST service & model inference endpoints
├── core/
│   ├── auditor_agent.py        # Deterministic 7-rule evidence engine
│   ├── hash_chain.py           # SHA-256 cryptographic audit chain & safe tamper demo
│   ├── investigation.py        # Unified InvestigationContext & InvestigationPipeline
│   └── report_generator.py     # Grounded report generator (Gemini LLM + deterministic template)
├── dashboard/
│   ├── app_streamlit.py        # Professional Streamlit compliance dashboard
│   └── dashboard.py            # Analytical Plotly Dash interface
├── data/
│   ├── datasets/               # 5 realistic financial datasets + README.md
│   ├── audit_chain.jsonl       # Tamper-evident SHA-256 JSONL audit ledger
│   ├── xgb_fraud_model.pkl     # Trained XGBoost classifier artifact
│   ├── train.csv / val.csv     # Training & validation splits
│   └── test.csv                # Holdout test split
├── scripts/
│   ├── build_dataset.py        # PaySim feature engineering pipeline (self-exclusion via shift)
│   ├── generate_datasets.py    # 5 realistic synthetic datasets generator
│   └── train_model.py          # XGBoost training with class weight balancing
├── tests/
│   └── test_audittrace.py      # Unit and integration tests
├── requirements.txt
├── run.py                      # Master service runner
└── README.md
```
