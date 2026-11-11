"""
core/investigation.py
=====================
Unified Investigation Context and End-to-End Pipeline Orchestrator.

Solves Transaction ID and Investigation ID synchronization:
- Generates a single, immutable InvestigationContext across all stages.
- Ensures identical transaction_id and investigation_id persist from ingestion
  through ML detection, auditor evidence, compliance reporting, and SHA-256 sealing.
- Provides atomic stage execution with fault isolation (preserves completed stages).
"""

import os
import uuid
import time
import pickle
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from core.auditor_agent import AuditorAgent, InvestigationResult
from core.report_generator import ReportGenerator
from core.hash_chain import AuditChainLedger, AuditRecord

logger = logging.getLogger("AuditTrace.Investigation")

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


def prepare_and_enrich_csv(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Takes any uploaded transaction DataFrame (raw PaySim, custom schema, or pre-engineered),
    validates the schema, maps standard fields, derives any missing historical features
    chronologically excluding the current row, and ensures unique transaction IDs.
    """
    df = df_raw.copy()

    # 1. Map column names to standard internal schema
    col_mapping = {
        "amount": "TransactionAmt",
        "nameOrig": "customer_id",
        "nameDest": "merchant_id",
        "isFraud": "is_fraud",
    }
    for old_col, new_col in col_mapping.items():
        if old_col in df.columns and new_col not in df.columns:
            df[new_col] = df[old_col]

    # Ensure amount column exists
    if "TransactionAmt" not in df.columns:
        # Check case-insensitive
        match = next((c for c in df.columns if c.lower() in ["amount", "transactionamt", "txn_amt", "val"]), None)
        if match:
            df["TransactionAmt"] = pd.to_numeric(df[match], errors="coerce").fillna(0.0)
        else:
            df["TransactionAmt"] = 0.0
    else:
        df["TransactionAmt"] = pd.to_numeric(df["TransactionAmt"], errors="coerce").fillna(0.0)

    # Ensure transaction_id
    if "transaction_id" not in df.columns:
        df["transaction_id"] = [f"TXN_{100000 + i:06d}" for i in range(len(df))]
    else:
        df["transaction_id"] = df["transaction_id"].astype(str)

    # Ensure customer_id & merchant_id
    if "customer_id" not in df.columns:
        df["customer_id"] = [f"C{np.random.randint(1000000, 9999999)}" for _ in range(len(df))]
    if "merchant_id" not in df.columns:
        df["merchant_id"] = [f"M{np.random.randint(1000000, 9999999)}" for _ in range(len(df))]

    # Ensure timestamp and step
    if "step" not in df.columns:
        df["step"] = [1 + (i // 5) for i in range(len(df))]
    else:
        df["step"] = pd.to_numeric(df["step"], errors="coerce").fillna(1).astype(int)

    if "timestamp" not in df.columns:
        from datetime import datetime, timedelta
        base_t = datetime(2024, 1, 1, 0, 0, 0)
        df["timestamp"] = [(base_t + timedelta(hours=int(s))).strftime("%Y-%m-%d %H:%M:%S") for s in df["step"]]

    # Check if all 11 model feature columns are already present
    has_all_features = all(c in df.columns for c in FEATURE_COLS)

    if not has_all_features:
        # Sort chronologically by step
        df = df.sort_values(["step", "transaction_id"]).reset_index(drop=True)

        # Step aggregates
        step_agg = df.groupby("step").agg(
            step_count=("TransactionAmt", "count"),
            step_avg=("TransactionAmt", "mean"),
            step_max=("TransactionAmt", "max"),
            step_std=("TransactionAmt", "std"),
        ).reset_index().sort_values("step").set_index("step")

        # Shift(1) to exclude current transaction from its historical baseline
        shifted_count = step_agg["step_count"].shift(1)
        shifted_avg = step_agg["step_avg"].shift(1)
        shifted_max = step_agg["step_max"].shift(1)
        shifted_std = step_agg["step_std"].shift(1)

        step_agg["r1_count"] = shifted_count.rolling(1, min_periods=1).sum()
        step_agg["r1_avg"] = shifted_avg.rolling(1, min_periods=1).mean()
        step_agg["r24_count"] = shifted_count.rolling(24, min_periods=1).sum()
        step_agg["r24_avg"] = shifted_avg.rolling(24, min_periods=1).mean()
        step_agg["r24_max"] = shifted_max.rolling(24, min_periods=1).max()
        step_agg["r24_std"] = shifted_std.rolling(24, min_periods=1).mean()
        step_agg["r7d_count"] = shifted_count.rolling(168, min_periods=1).sum()
        step_agg["r7d_avg"] = shifted_avg.rolling(168, min_periods=1).mean()

        step_agg = step_agg.reset_index()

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

        # Rigorous Z-score
        hist_std = df["r24_std"].fillna(0)
        std_safe = np.where(hist_std > 1.0, hist_std, df["avg_amt_24h"] * 0.35 + 1.0)
        df["amount_zscore_24h"] = np.where(
            std_safe > 0,
            (df["TransactionAmt"] - df["avg_amt_24h"]) / std_safe,
            0.0
        ).clip(-10.0, 15.0).round(4)

        # Diurnal night flag
        try:
            hours = pd.to_datetime(df["timestamp"]).dt.hour
            df["is_night_txn"] = np.where((hours >= 22) | (hours <= 5), 1, 0)
        except Exception:
            df["is_night_txn"] = np.where((df["step"] % 24 >= 22) | (df["step"] % 24 <= 5), 1, 0)

        # Velocity risk heuristic
        q95 = max(1.0, float(df["txn_count_24h"].quantile(0.95)))
        sys_busy = (df["txn_count_24h"] / q95).clip(0.0, 1.0)
        amt_spike = np.where(
            df["avg_amt_7d"] > 0,
            (df["TransactionAmt"] / (df["avg_amt_7d"] + 1e-9)).clip(0.0, 10.0) / 10.0,
            0.5
        )
        drain = np.zeros(len(df))
        if "oldbalanceOrg" in df.columns and "newbalanceOrig" in df.columns:
            drain = np.where(
                df["oldbalanceOrg"] > 0,
                (df["oldbalanceOrg"] - df["newbalanceOrig"]) / (df["oldbalanceOrg"] + 1e-9),
                0.0
            ).clip(0.0, 1.0)

        df["velocity_risk"] = (
            0.30 * sys_busy +
            0.35 * amt_spike +
            0.25 * drain +
            0.10 * (df["is_night_txn"] * 0.15)
        ).clip(0.0, 1.0).round(4)

        drop_cols = ["r1_count", "r1_avg", "r24_count", "r24_avg", "r24_max", "r24_std", "r7d_count", "r7d_avg"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Clean numeric types
    for c in FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    return df


@dataclass
class InvestigationContext:
    investigation_id: str
    transaction_id: str
    originator_id: str
    counterparty_id: str
    transaction_data: Dict[str, Any]
    feature_vector: Dict[str, float]
    model_result: Optional[Dict[str, Any]] = None
    investigation_result: Optional[Dict[str, Any]] = None
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    compliance_report: Optional[Dict[str, Any]] = None
    audit_block: Optional[Dict[str, Any]] = None
    human_review: Optional[Dict[str, Any]] = None
    status: str = "INITIATED"
    errors: List[str] = field(default_factory=list)
    timestamps: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class InvestigationPipeline:
    """
    Automated single-click orchestrator executing:
    Stage 1: ML Model Detection & Scoring
    Stage 2: Deterministic Auditor Agent Evidence
    Stage 3: Grounded Compliance Reporting
    Stage 4: Cryptographic SHA-256 Ledger Sealing
    Stage 5: Hash Chain Verification
    """

    _model = None
    _threshold = 0.85
    _roc_auc = 0.9441
    _model_path = Path(__file__).resolve().parent.parent / "data" / "xgb_fraud_model.pkl"

    def __init__(
        self,
        ledger: Optional[AuditChainLedger] = None,
        auditor: Optional[AuditorAgent] = None,
        reporter: Optional[ReportGenerator] = None,
        threshold: Optional[float] = None
    ):
        self._load_model()
        self.threshold = threshold if threshold is not None else self._threshold
        self.auditor = auditor or AuditorAgent()
        self.reporter = reporter or ReportGenerator()
        self.ledger = ledger or AuditChainLedger()

    @classmethod
    def _load_model(cls):
        if cls._model is None and cls._model_path.exists():
            try:
                with open(cls._model_path, "rb") as f:
                    artifact = pickle.load(f)
                cls._model = artifact.get("model")
                cls._threshold = round(float(artifact.get("threshold", 0.85)), 2)
                cls._roc_auc = round(float(artifact.get("roc_auc", 0.9441)), 4)
                logger.info("Successfully loaded XGBoost fraud model.")
            except Exception as e:
                logger.error(f"Failed to load XGBoost model from {cls._model_path}: {e}")

    @classmethod
    def create_context(cls, txn_record: Dict[str, Any], investigation_id: Optional[str] = None) -> InvestigationContext:
        """
        Creates a synchronized context from any valid transaction record.
        Ensures consistent ID propagation across all investigation phases.
        """
        inv_id = investigation_id or f"INV_{uuid.uuid4().hex[:8].upper()}"
        
        txn_id = str(
            txn_record.get("transaction_id")
            or txn_record.get("nameOrig")
            or f"TXN_{uuid.uuid4().hex[:6].upper()}"
        )
        
        orig_id = str(
            txn_record.get("customer_id")
            or txn_record.get("nameOrig")
            or "CUST_UNKNOWN"
        )
        
        dest_id = str(
            txn_record.get("merchant_id")
            or txn_record.get("nameDest")
            or "DEST_UNKNOWN"
        )

        # Extract features
        amt = float(txn_record.get("TransactionAmt", txn_record.get("amount", 0.0)))
        features = {
            "TransactionAmt": amt,
            "txn_count_1h": int(txn_record.get("txn_count_1h", 1)),
            "txn_count_24h": int(txn_record.get("txn_count_24h", 5)),
            "txn_count_7d": int(txn_record.get("txn_count_7d", 20)),
            "avg_amt_1h": float(txn_record.get("avg_amt_1h", amt)),
            "avg_amt_24h": float(txn_record.get("avg_amt_24h", amt)),
            "avg_amt_7d": float(txn_record.get("avg_amt_7d", amt)),
            "max_amt_24h": float(txn_record.get("max_amt_24h", amt)),
            "amount_zscore_24h": float(txn_record.get("amount_zscore_24h", 0.0)),
            "velocity_risk": float(txn_record.get("velocity_risk", 0.1)),
            "is_night_txn": int(txn_record.get("is_night_txn", 0)),
        }

        # Normalize raw record with both PaySim and engineered keys
        normalized_data = dict(txn_record)
        normalized_data["transaction_id"] = txn_id
        normalized_data["customer_id"] = orig_id
        normalized_data["merchant_id"] = dest_id
        normalized_data["TransactionAmt"] = amt

        return InvestigationContext(
            investigation_id=inv_id,
            transaction_id=txn_id,
            originator_id=orig_id,
            counterparty_id=dest_id,
            transaction_data=normalized_data,
            feature_vector=features,
            timestamps={"created": datetime.utcnow().isoformat()}
        )

    def run_detection(self, ctx: InvestigationContext) -> InvestigationContext:
        """Stage 1: XGBoost Model Evaluation & Risk Scoring"""
        t0 = time.time()
        try:
            if self._model is None:
                raise RuntimeError("XGBoost model is not loaded.")

            # Create dataframe with exact training feature order
            feat_df = pd.DataFrame([ctx.feature_vector])[FEATURE_COLS]
            
            # Predict probability
            prob = float(self._model.predict_proba(feat_df)[0][1])
            is_flagged = bool(prob >= self.threshold)

            # Assign risk tier
            if prob >= 0.85:
                risk_tier = "CRITICAL"
            elif prob >= 0.60:
                risk_tier = "HIGH"
            elif prob >= 0.35:
                risk_tier = "MEDIUM"
            else:
                risk_tier = "LOW"

            ctx.model_result = {
                "fraud_score": round(prob, 4),
                "is_fraud": is_flagged,
                "risk_level": risk_tier,
                "risk_tier": risk_tier,
                "classification": "FLAGGED FOR INVESTIGATION" if is_flagged else "NORMAL ROUTINE",
                "threshold_used": self.threshold,
                "model_version": "XGBoost_v2.0.3_PaySim",
                "is_calibrated": False,
                "score_label": "Estimated Fraud Risk Score",
                "latency_ms": round((time.time() - t0) * 1000, 2),
            }
            ctx.timestamps["stage_1_detect"] = datetime.utcnow().isoformat()
        except Exception as e:
            msg = f"Stage 1 (Detection) failed: {str(e)}"
            logger.error(msg)
            ctx.errors.append(msg)
            ctx.model_result = {
                "fraud_score": 0.0,
                "is_fraud": False,
                "risk_level": "UNKNOWN",
                "classification": "EVALUATION FAILED",
                "threshold_used": self.threshold,
                "error": str(e)
            }
        return ctx

    def run_auditor(self, ctx: InvestigationContext) -> InvestigationContext:
        """Stage 2: Deterministic Rule-Based Evidence Reconstruction"""
        try:
            # Pass consistent investigation context into auditor
            investigation_res = self.auditor.investigate(
                txn=ctx.transaction_data,
                model_prediction=ctx.model_result,
                investigation_id=ctx.investigation_id
            )
            
            ctx.investigation_result = investigation_res.model_dump()
            ctx.evidence = [e.model_dump() for e in investigation_res.evidence_items]
            ctx.timestamps["stage_2_audit"] = datetime.utcnow().isoformat()
        except Exception as e:
            msg = f"Stage 2 (Auditor Agent) failed: {str(e)}"
            logger.error(msg)
            ctx.errors.append(msg)
        return ctx

    def run_report(self, ctx: InvestigationContext) -> InvestigationContext:
        """Stage 3: Evidence-Grounded Compliance Report Generation"""
        try:
            report_data = self.reporter.generate_report(
                transaction_ref=ctx.transaction_id,
                customer_ref=ctx.originator_id,
                detection_result=ctx.model_result or {},
                investigation_result=ctx.investigation_result or {},
                investigation_id=ctx.investigation_id,
                counterparty_ref=ctx.counterparty_id
            )
            ctx.compliance_report = report_data
            ctx.timestamps["stage_3_report"] = datetime.utcnow().isoformat()
        except Exception as e:
            msg = f"Stage 3 (Report Generation) failed: {str(e)}"
            logger.error(msg)
            ctx.errors.append(msg)
        return ctx

    def run_sealing(self, ctx: InvestigationContext) -> InvestigationContext:
        """Stage 4 & 5: SHA-256 Ledger Sealing and Verification"""
        try:
            summary_snippet = ""
            if ctx.compliance_report:
                summary_snippet = ctx.compliance_report.get("executive_summary", "")

            audit_block = self.ledger.append_event(
                event_id=f"EVT_{ctx.investigation_id}",
                transaction_ref=ctx.transaction_id,
                model_metadata=ctx.model_result or {},
                structured_evidence=ctx.evidence,
                report_summary=summary_snippet,
                investigator="AuditTrace_Pipeline_v2",
                investigation_id=ctx.investigation_id,
                customer_ref=ctx.originator_id,
                counterparty_ref=ctx.counterparty_id
            )
            ctx.audit_block = audit_block
            ctx.timestamps["stage_4_seal"] = datetime.utcnow().isoformat()

            # Verify chain
            ver_res = self.ledger.verify_chain()
            ctx.timestamps["stage_5_verify"] = datetime.utcnow().isoformat()
            if not ver_res.get("is_valid"):
                ctx.errors.append(f"Chain verification failed after sealing: {ver_res.get('message')}")
        except Exception as e:
            msg = f"Stage 4/5 (Audit Chain) failed: {str(e)}"
            logger.error(msg)
            ctx.errors.append(msg)
        return ctx

    def run_full_investigation(self, ctx: InvestigationContext) -> InvestigationContext:
        """
        Executes the entire end-to-end pipeline automatically in order:
        Detect -> Audit -> Report -> Seal -> Verify
        """
        ctx.status = "IN_PROGRESS"
        
        ctx = self.run_detection(ctx)
        ctx = self.run_auditor(ctx)
        ctx = self.run_report(ctx)
        ctx = self.run_sealing(ctx)

        if ctx.errors:
            ctx.status = "PARTIAL_FAILURE"
        else:
            ctx.status = "COMPLETED"

        return ctx

    def run_batch_investigation(self, df_records: pd.DataFrame, limit: int = 50) -> List[InvestigationContext]:
        """
        Runs batch evaluation on multiple transactions from a dataset.
        Optimized: Performs batch ML detection and auditor evidence,
        generates detailed reports for flagged or requested items.
        """
        results = []
        sample_df = df_records.head(limit)

        for _, row in sample_df.iterrows():
            ctx = self.create_context(row.to_dict())
            ctx = self.run_detection(ctx)
            ctx = self.run_auditor(ctx)

            # Generate report and seal for flagged or high-risk transactions
            if ctx.model_result and (ctx.model_result.get("is_fraud") or ctx.model_result.get("fraud_score", 0) >= 0.5):
                ctx = self.run_report(ctx)
                ctx = self.run_sealing(ctx)
            
            ctx.status = "COMPLETED" if not ctx.errors else "PARTIAL_FAILURE"
            results.append(ctx)

        return results
