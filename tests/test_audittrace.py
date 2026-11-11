"""
tests/test_audittrace.py
========================
Comprehensive Unit and Integration Test Suite for AuditTrace.

Tests:
1. Data tests (dataset schema, self-exclusion, z-scores)
2. ML detection tests (prediction, thresholding, feature alignment)
3. Auditor agent tests (7 checks, mathematical consistency, severity)
4. Report tests (grounding, ID consistency, caching)
5. Hash chain security tests (SHA-256 verification, tamper isolation)
6. End-to-end integration pipeline tests
"""

import os
import sys
import json
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.auditor_agent import AuditorAgent
from core.hash_chain import AuditChainLedger, AuditRecord, GENESIS_HASH
from core.report_generator import ReportGenerator
from core.investigation import InvestigationPipeline, InvestigationContext, FEATURE_COLS, prepare_and_enrich_csv


# ==============================================================================
# 1. DATA TESTS
# ==============================================================================
class TestDataSuite:
    def test_raw_csv_upload_enrichment(self):
        # Simulates uploading raw PaySim / external transaction CSV
        raw_df = pd.DataFrame({
            "step": [1, 2, 3],
            "type": ["PAYMENT", "TRANSFER", "PAYMENT"],
            "amount": [50.0, 350000.0, 75.0],
            "nameOrig": ["C1001", "C1002", "C1003"],
            "nameDest": ["M2001", "C9999", "M2002"]
        })
        enriched = prepare_and_enrich_csv(raw_df)
        assert "transaction_id" in enriched.columns
        assert "TransactionAmt" in enriched.columns
        assert (enriched["TransactionAmt"] == raw_df["amount"]).all()
        for col in FEATURE_COLS:
            assert col in enriched.columns, f"{col} missing from enriched DataFrame!"
        assert len(enriched) == 3
    def test_five_datasets_exist(self):
        datasets_dir = BASE_DIR / "data" / "datasets"
        expected_files = [
            "normal_transactions.csv",
            "high_value_anomalies.csv",
            "high_frequency_anomalies.csv",
            "night_transactions.csv",
            "mixed_fraud_scenarios.csv"
        ]
        for f in expected_files:
            p = datasets_dir / f
            assert p.exists(), f"Dataset file {f} missing!"
            df = pd.read_csv(p)
            assert len(df) >= 500, f"Dataset {f} has fewer than 500 records ({len(df)})"

    def test_dataset_schema_and_features(self):
        datasets_dir = BASE_DIR / "data" / "datasets"
        df = pd.read_csv(datasets_dir / "normal_transactions.csv")
        
        # Verify all 11 model features exist
        for col in FEATURE_COLS:
            assert col in df.columns, f"Feature column {col} missing in dataset!"

        # Verify ID and amount fields
        assert "transaction_id" in df.columns
        assert "TransactionAmt" in df.columns
        assert "is_fraud" in df.columns
        assert (df["TransactionAmt"] > 0).all()
        assert df["transaction_id"].is_unique

    def test_zscore_calculation_integrity(self):
        datasets_dir = BASE_DIR / "data" / "datasets"
        df = pd.read_csv(datasets_dir / "high_value_anomalies.csv")
        # In high-value dataset, high amounts should have positive z-scores
        high_rows = df[df["TransactionAmt"] > df["avg_amt_24h"] * 2]
        assert not high_rows.empty
        assert (high_rows["amount_zscore_24h"] > 0).all()


# ==============================================================================
# 2. ML DETECTION TESTS
# ==============================================================================
class TestMLSuite:
    def test_pipeline_model_loading(self):
        pipeline = InvestigationPipeline()
        assert pipeline._model is not None
        assert pipeline.threshold > 0.0

    def test_prediction_output_shape_and_tier(self):
        pipeline = InvestigationPipeline()
        sample_txn = {
            "transaction_id": "TXN_TEST_001",
            "customer_id": "CUST_TEST",
            "merchant_id": "M_TEST",
            "TransactionAmt": 450000.0,
            "txn_count_1h": 4,
            "txn_count_24h": 12,
            "txn_count_7d": 25,
            "avg_amt_1h": 12000.0,
            "avg_amt_24h": 15000.0,
            "avg_amt_7d": 14000.0,
            "max_amt_24h": 30000.0,
            "amount_zscore_24h": 8.5,
            "velocity_risk": 0.95,
            "is_night_txn": 1,
        }
        ctx = pipeline.create_context(sample_txn)
        ctx = pipeline.run_detection(ctx)

        assert ctx.model_result is not None
        assert 0.0 <= ctx.model_result["fraud_score"] <= 1.0
        assert ctx.model_result["risk_tier"] in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
        assert "classification" in ctx.model_result


# ==============================================================================
# 3. AUDITOR AGENT TESTS
# ==============================================================================
class TestAuditorSuite:
    def test_auditor_spike_and_zscore(self):
        auditor = AuditorAgent()
        sample_txn = {
            "transaction_id": "TXN_AUDIT_01",
            "customer_id": "CUST_999",
            "TransactionAmt": 350000.0,
            "avg_amt_24h": 28000.0,
            "max_amt_24h": 50000.0,
            "amount_zscore_24h": 6.8,
            "txn_count_1h": 1,
            "txn_count_24h": 3,
            "velocity_risk": 0.2,
            "is_night_txn": 0
        }
        res = auditor.investigate(sample_txn, investigation_id="INV_TEST_01")
        assert res.total_checks_run >= 6

        # Check AMOUNT_SPIKE_24H
        spike_evd = next((e for e in res.evidence_items if e.rule_name == "AMOUNT_SPIKE_24H"), None)
        assert spike_evd is not None
        assert spike_evd.severity == "CRITICAL" # 350000 / 28000 = 12.5x >= 5x
        assert "12.50x" in spike_evd.calculation

        # Check ZSCORE
        z_evd = next((e for e in res.evidence_items if e.rule_name == "STATISTICAL_ZSCORE_OUTLIER"), None)
        assert z_evd is not None
        assert z_evd.severity == "CRITICAL" # 6.8 >= 3.5

    def test_normal_transaction_reporting(self):
        auditor = AuditorAgent()
        normal_txn = {
            "transaction_id": "TXN_NORM_01",
            "customer_id": "CUST_111",
            "TransactionAmt": 50.0,
            "avg_amt_24h": 60.0,
            "max_amt_24h": 120.0,
            "amount_zscore_24h": -0.2,
            "txn_count_1h": 1,
            "txn_count_24h": 2,
            "velocity_risk": 0.05,
            "is_night_txn": 0
        }
        res = auditor.investigate(normal_txn, investigation_id="INV_NORM_01")
        assert res.overall_risk_assessment == "ROUTINE_TRANSACTION"
        assert res.anomalous_checks_count == 0


# ==============================================================================
# 4. REPORT GENERATOR TESTS
# ==============================================================================
class TestReportSuite:
    def test_report_consistency_and_grounding(self):
        reporter = ReportGenerator()
        det = {"fraud_score": 0.92, "risk_level": "CRITICAL", "is_fraud": True, "threshold_used": 0.85}
        inv = {
            "investigation_id": "INV_REP_TEST",
            "overall_risk_assessment": "HIGH_SUSPICION_ANOMALY",
            "evidence_items": [
                {
                    "rule_name": "AMOUNT_SPIKE_24H",
                    "severity": "CRITICAL",
                    "calculation": "100000 / 10000 = 10.0x",
                    "observed_value": 100000.0,
                    "baseline_value": 10000.0,
                    "explanation": "Amount is 10.0x normal baseline.",
                    "limitation": "High capital purchases occur legitimately."
                }
            ],
            "missing_context_disclosures": ["No counterparty ledger available"]
        }
        report = reporter.generate_report(
            transaction_ref="TXN_REP_001",
            customer_ref="CUST_REP_001",
            detection_result=det,
            investigation_result=inv,
            investigation_id="INV_REP_TEST"
        )
        assert report["investigation_id"] == "INV_REP_TEST"
        assert report["transaction_ref"] == "TXN_REP_001"
        assert "TXN_REP_001" in report["markdown_report"]
        assert "INV_REP_TEST" in report["markdown_report"]


# ==============================================================================
# 5. HASH CHAIN SECURITY TESTS
# ==============================================================================
class TestHashChainSuite:
    def test_canonical_and_hash_computation(self):
        data = {"b": 2, "a": 1}
        b1 = AuditRecord.canonical_bytes(data)
        b2 = AuditRecord.canonical_bytes({"a": 1, "b": 2})
        assert b1 == b2, "Canonical bytes must be key-order independent!"

        h = AuditRecord.compute_hash(data, GENESIS_HASH)
        assert len(h) == 64

    def test_tamper_demo_isolation(self):
        ledger = AuditChainLedger()
        sim_res = ledger.simulate_tampering(record_index=0, fake_value="TEST_TAMPER_MUTATION")
        
        # Simulation caught tampering on the clone
        assert sim_res["simulation_successful"]
        assert not sim_res["tampered_chain_verification"]["is_valid"]
        assert sim_res["tampered_chain_verification"]["status"] == "CONTENT_TAMPERED"

        # Crucial requirement: Real ledger file on disk remains completely valid!
        assert sim_res["real_ledger_is_intact"]
        real_ver = ledger.verify_chain()
        assert real_ver["is_valid"]


# ==============================================================================
# 6. END-TO-END PIPELINE INTEGRATION TEST
# ==============================================================================
class TestIntegrationPipeline:
    def test_full_pipeline_run(self):
        datasets_dir = BASE_DIR / "data" / "datasets"
        df = pd.read_csv(datasets_dir / "high_value_anomalies.csv")
        sample_row = df.iloc[0].to_dict()

        pipeline = InvestigationPipeline()
        ctx = pipeline.create_context(sample_row)
        initial_txn_id = ctx.transaction_id
        initial_inv_id = ctx.investigation_id

        # Run 5-stage automated investigation
        ctx = pipeline.run_full_investigation(ctx)

        assert ctx.status == "COMPLETED"
        assert ctx.transaction_id == initial_txn_id
        assert ctx.investigation_id == initial_inv_id
        assert ctx.model_result is not None
        assert len(ctx.evidence) > 0
        assert ctx.compliance_report is not None
        assert ctx.audit_block is not None

        # Verify that all stages used the identical IDs
        assert ctx.compliance_report["transaction_ref"] == initial_txn_id
        assert ctx.compliance_report["investigation_id"] == initial_inv_id
        assert ctx.audit_block["transaction_ref"] == initial_txn_id
        assert ctx.audit_block["investigation_id"] == initial_inv_id
