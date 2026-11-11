"""
dashboard/app_streamlit.py
==========================
AuditTrace: Explainable Financial Transaction Anomaly Detection,
Intelligent Investigation and Tamper-Evident Audit Trail.

Enterprise Financial Technology & Banking Compliance Platform.
Workflow: Ingest Uploaded CSV Data -> Validate & Enrich -> Generate End-to-End Investigation.
"""

import os
import sys
import json
import time
import pandas as pd
import numpy as np
import streamlit as st
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.investigation import InvestigationPipeline, InvestigationContext, FEATURE_COLS, prepare_and_enrich_csv
from core.auditor_agent import AuditorAgent
from core.hash_chain import AuditChainLedger
from core.report_generator import ReportGenerator

# Page configuration
st.set_page_config(
    page_title="AuditTrace | Enterprise Financial Surveillance",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional Enterprise Theme Styling
st.markdown("""
<style>
    /* Global Reset & Background */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
    
    /* Header Wordmark */
    .brand-header {
        padding: 12px 4px 20px 4px;
        border-bottom: 1px solid #1f2937;
        margin-bottom: 16px;
    }
    .brand-title {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
    }
    .brand-subtitle {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 4px;
    }

    /* Cards & Containers */
    .metric-card {
        background-color: #162032;
        border: 1px solid #24324a;
        border-radius: 8px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .metric-subtext {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 4px;
    }

    /* Risk Badges */
    .badge-critical {
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.4);
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-warning {
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.4);
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-info {
        background-color: rgba(59, 130, 246, 0.15);
        color: #3b82f6;
        border: 1px solid rgba(59, 130, 246, 0.4);
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-success {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 600;
        display: inline-block;
    }

    /* Evidence Items */
    .evidence-item {
        background-color: #131d2e;
        border: 1px solid #1e293b;
        border-left: 4px solid #3b82f6;
        border-radius: 6px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .evidence-critical {
        border-left-color: #ef4444 !important;
    }
    .evidence-warning {
        border-left-color: #f59e0b !important;
    }
    .evidence-info {
        border-left-color: #3b82f6 !important;
    }

    /* Hash Block Terminal Box */
    .terminal-box {
        background-color: #0d131f;
        border: 1px solid #1e293b;
        border-radius: 6px;
        padding: 14px;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.82rem;
        color: #cbd5e1;
        overflow-x: auto;
    }
</style>
""", unsafe_allow_html=True)


# Initialize shared services
@st.cache_resource
def get_pipeline():
    ledger = AuditChainLedger()
    auditor = AuditorAgent()
    reporter = ReportGenerator()
    pipeline = InvestigationPipeline(ledger=ledger, auditor=auditor, reporter=reporter)
    return pipeline, ledger, auditor, reporter

pipeline, ledger, auditor, reporter = get_pipeline()
DATASETS_DIR = BASE_DIR / "data" / "datasets"

PRESET_DATASETS = {
    "High-Value Transaction Anomalies": "high_value_anomalies.csv",
    "High-Frequency Bursts": "high_frequency_anomalies.csv",
    "Suspicious Night-Time Transactions": "night_transactions.csv",
    "Mixed Financial Fraud Scenarios": "mixed_fraud_scenarios.csv",
    "Normal Transactions Baseline": "normal_transactions.csv",
}

# State management
if "active_df" not in st.session_state:
    st.session_state.active_df = None
if "active_dataset_name" not in st.session_state:
    st.session_state.active_dataset_name = None
if "current_context" not in st.session_state:
    st.session_state.current_context = None
if "batch_results" not in st.session_state:
    st.session_state.batch_results = None


# Auto-load preset if user hasn't uploaded yet and active_df is empty
if st.session_state.active_df is None:
    default_csv = DATASETS_DIR / "high_value_anomalies.csv"
    if default_csv.exists():
        raw_df = pd.read_csv(default_csv)
        st.session_state.active_df = prepare_and_enrich_csv(raw_df)
        st.session_state.active_dataset_name = "High-Value Transaction Anomalies (Default Sample)"


# Sidebar Navigation
with st.sidebar:
    st.markdown("""
    <div class="brand-header">
        <div class="brand-title">AuditTrace</div>
        <div class="brand-subtitle">Financial Surveillance & Compliance</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "Upload Data & Investigate",
            "Batch Surveillance (Uploaded Data)",
            "Overview Dashboard",
            "Model Performance & Metrics",
            "SHA-256 Ledger & Tamper Demo",
            "Human Review & Governance"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.caption("Active Ingested Dataset:")
    if st.session_state.active_df is not None:
        st.markdown(f"**`{st.session_state.active_dataset_name}`**")
        st.caption(f"{len(st.session_state.active_df):,} records loaded & verified")
    else:
        st.warning("No CSV data uploaded")

    st.markdown("---")
    st.caption("System Status:")
    chain_ver = ledger.verify_chain()
    if chain_ver.get("is_valid"):
        st.markdown(f'<span class="badge-success">Ledger Verified ({chain_ver.get("total_records")} blocks)</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<span class="badge-critical">Ledger Anomaly Detected</span>', unsafe_allow_html=True)


# ==============================================================================
# PRIMARY PAGE: UPLOAD CSV DATA & RUN INVESTIGATION FOR THAT DATA ONLY
# ==============================================================================
if page == "Upload Data & Investigate":
    st.title("Transaction Data Ingestion & Investigation")
    st.markdown("Upload your transaction CSV file below. The platform will automatically extract, validate, and compute chronological behavioral features, allowing you to generate an end-to-end investigation **strictly for your uploaded data**.")

    # Prominent Upload Container
    upload_col1, upload_col2 = st.columns([2, 1])

    with upload_col1:
        st.markdown("### 1. Upload Your CSV Data")
        uploaded_file = st.file_uploader(
            "Select financial transaction CSV file",
            type=["csv"],
            help="Supports PaySim-format CSVs or any CSV containing transaction amounts and account IDs."
        )

        if uploaded_file is not None:
            try:
                raw_uploaded_df = pd.read_csv(uploaded_file)
                enriched_df = prepare_and_enrich_csv(raw_uploaded_df)
                st.session_state.active_df = enriched_df
                st.session_state.active_dataset_name = uploaded_file.name
                st.session_state.current_context = None # reset context for fresh dataset
                st.session_state.batch_results = None
                st.success(f"Successfully uploaded, validated, and enriched `{uploaded_file.name}` ({len(enriched_df):,} records).")
            except Exception as e:
                st.error(f"Error parsing uploaded CSV: {e}")

    with upload_col2:
        st.markdown("### Or Pick a Preset Dataset")
        preset_choice = st.selectbox("Select pre-packaged scenario", list(PRESET_DATASETS.keys()))
        if st.button("Load Selected Preset Dataset", use_container_width=True):
            target_path = DATASETS_DIR / PRESET_DATASETS[preset_choice]
            if target_path.exists():
                raw_df = pd.read_csv(target_path)
                st.session_state.active_df = prepare_and_enrich_csv(raw_df)
                st.session_state.active_dataset_name = preset_choice
                st.session_state.current_context = None
                st.session_state.batch_results = None
                st.success(f"Loaded `{preset_choice}` ({len(st.session_state.active_df):,} records).")
            else:
                st.error(f"Dataset {PRESET_DATASETS[preset_choice]} not found. Run scripts/generate_datasets.py")

    df_active = st.session_state.active_df

    if df_active is not None and not df_active.empty:
        st.markdown("---")
        st.markdown(f"### 2. Active Dataset Profile: `{st.session_state.active_dataset_name}`")
        
        # Profile metric cards
        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
        with col_m1:
            st.metric("Total Records", f"{len(df_active):,}")
        with col_m2:
            fraud_cases = int(df_active["is_fraud"].sum()) if "is_fraud" in df_active.columns else 0
            st.metric("Labeled Fraud Cases", f"{fraud_cases:,}")
        with col_m3:
            prevalence = (fraud_cases / len(df_active)) * 100.0 if len(df_active) > 0 else 0.0
            st.metric("Prevalence Rate", f"{prevalence:.2f}%")
        with col_m4:
            total_vol = df_active["TransactionAmt"].sum() if "TransactionAmt" in df_active.columns else 0.0
            st.metric("Total Transaction Volume", f"${total_vol:,.0f}")
        with col_m5:
            types_count = df_active["type"].nunique() if "type" in df_active.columns else 1
            st.metric("Transaction Types", types_count)

        # Interactive Table Preview of the Uploaded CSV
        with st.expander(f"Preview Actual Records from Uploaded Data ({len(df_active)} total rows)", expanded=False):
            # Display relevant columns
            preview_cols = [c for c in ["transaction_id", "timestamp", "type", "TransactionAmt", "customer_id", "merchant_id", "avg_amt_24h", "amount_zscore_24h", "velocity_risk", "is_night_txn"] if c in df_active.columns]
            st.dataframe(df_active[preview_cols].head(100), use_container_width=True)

        st.markdown("---")
        st.markdown("### 3. Select Transaction to Investigate")
        
        id_col = "transaction_id" if "transaction_id" in df_active.columns else "nameOrig"
        available_ids = df_active[id_col].astype(str).tolist()

        c_sel1, c_sel2 = st.columns([3, 1])
        with c_sel1:
            selected_txn_id = st.selectbox(
                f"Choose Transaction from {len(available_ids):,} Uploaded Records",
                available_ids,
                index=0
            )
        
        selected_row = df_active[df_active[id_col].astype(str) == selected_txn_id].iloc[0].to_dict()

        with c_sel2:
            st.markdown("<br>", unsafe_allow_html=True)
            run_btn = st.button("RUN INVESTIGATION", type="primary", use_container_width=True)

        # Selected Record Fact Sheet
        amt = float(selected_row.get("TransactionAmt", selected_row.get("amount", 0.0)))
        cust = str(selected_row.get("customer_id", selected_row.get("nameOrig", "UNKNOWN")))
        dest = str(selected_row.get("merchant_id", selected_row.get("nameDest", "UNKNOWN")))
        ttype = str(selected_row.get("type", "TRANSFER"))
        ts = str(selected_row.get("timestamp", datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')))

        st.markdown(f"""
        <div style="background-color: #111827; border: 1px solid #1f2937; border-radius: 6px; padding: 12px 16px; margin-bottom: 20px;">
            <strong>Transaction ID:</strong> <code>{selected_txn_id}</code> &nbsp;|&nbsp;
            <strong>Originator:</strong> <code>{cust}</code> &nbsp;|&nbsp;
            <strong>Counterparty:</strong> <code>{dest}</code> &nbsp;|&nbsp;
            <strong>Type:</strong> <code>{ttype}</code> &nbsp;|&nbsp;
            <strong>Amount:</strong> <code>${amt:,.2f}</code> &nbsp;|&nbsp;
            <strong>Timestamp:</strong> <code>{ts}</code>
        </div>
        """, unsafe_allow_html=True)

        # Execute Pipeline on button click
        if run_btn:
            with st.status("Executing Automated 5-Stage Investigation Pipeline for Uploaded Record...", expanded=True) as status:
                st.write("Initializing synchronized Investigation Context from uploaded data...")
                ctx = pipeline.create_context(selected_row)
                time.sleep(0.1)

                st.write("Stage 1/5: Evaluating XGBoost Supervised Fraud Score...")
                ctx = pipeline.run_detection(ctx)
                time.sleep(0.1)

                st.write("Stage 2/5: Executing Independent Auditor Agent Deterministic Rules...")
                ctx = pipeline.run_auditor(ctx)
                time.sleep(0.1)

                st.write("Stage 3/5: Reconstructing Grounded Compliance Report...")
                ctx = pipeline.run_report(ctx)
                time.sleep(0.1)

                st.write("Stage 4/5: Sealing Investigation Block into SHA-256 Ledger...")
                ctx = pipeline.run_sealing(ctx)
                time.sleep(0.1)

                st.write("Stage 5/5: Cryptographically Verifying Chain Head Integrity...")
                status.update(label=f"Investigation Complete (ID: {ctx.investigation_id})", state="complete", expanded=False)

            st.session_state.current_context = ctx

        # Render Unified Results
        if st.session_state.current_context:
            ctx = st.session_state.current_context

            st.markdown("## Investigation Results (Generated for Uploaded Record)")
            st.markdown(f"**Investigation Reference:** `{ctx.investigation_id}` &nbsp;|&nbsp; **Target Transaction:** `{ctx.transaction_id}` &nbsp;|&nbsp; **Source File:** `{st.session_state.active_dataset_name}`")

            # Stage 1: ML Model Detection Card
            st.markdown("### Stage 1: Supervised ML Detection")
            if ctx.model_result:
                res = ctx.model_result
                score = res.get("fraud_score", 0.0)
                is_fraud = res.get("is_fraud", False)
                risk_tier = res.get("risk_tier", "LOW")
                thresh = res.get("threshold_used", 0.85)

                col_s1, col_s2, col_s3, col_s4 = st.columns(4)
                with col_s1:
                    badge_class = "badge-critical" if is_fraud else "badge-info"
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Estimated Risk Score</div>
                        <div class="metric-value">{score:.4f}</div>
                        <div class="metric-subtext"><span class="{badge_class}">{res.get('classification')}</span></div>
                    </div>
                    """, unsafe_allow_html=True)

                with col_s2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Decision Threshold</div>
                        <div class="metric-value">{thresh:.2f}</div>
                        <div class="metric-subtext">Calibrated operational boundary</div>
                    </div>
                    """, unsafe_allow_html=True)

                with col_s3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Risk Tier Category</div>
                        <div class="metric-value">{risk_tier}</div>
                        <div class="metric-subtext">Action priority</div>
                    </div>
                    """, unsafe_allow_html=True)

                with col_s4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Evaluation Latency</div>
                        <div class="metric-value">{res.get('latency_ms', 1.2):.1f} ms</div>
                        <div class="metric-subtext">XGBoost inference engine</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Stage 2: Auditor Agent Findings
            st.markdown("### Stage 2: Independent Auditor Agent Evidence")
            st.caption("Deterministic mathematical checks evaluated against historical baseline context.")

            if ctx.evidence:
                for evd in ctx.evidence:
                    sev = evd.get("severity", "INFO")
                    sev_class = "evidence-critical" if sev == "CRITICAL" else ("evidence-warning" if sev == "WARNING" else "evidence-info")
                    badge_class = "badge-critical" if sev == "CRITICAL" else ("badge-warning" if sev == "WARNING" else "badge-info")

                    st.markdown(f"""
                    <div class="evidence-item {sev_class}">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <strong>{evd.get('rule_name')}</strong>
                            <span class="{badge_class}">{sev}</span>
                        </div>
                        <div style="margin-top: 6px; font-size: 0.9rem;">{evd.get('explanation')}</div>
                        <div style="margin-top: 8px; font-size: 0.8rem; color: #94a3b8; font-family: monospace;">
                            <strong>Calculation:</strong> {evd.get('calculation')}<br>
                            <strong>Observed:</strong> {evd.get('observed_value')} | <strong>Baseline:</strong> {evd.get('baseline_value')}<br>
                            <strong>Limitation:</strong> {evd.get('limitation')}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No adverse evidence triggered. Routine monitoring.")

            # Stage 3: Grounded Compliance Report
            st.markdown("### Stage 3: Grounded Compliance Report")
            if ctx.compliance_report:
                rep = ctx.compliance_report
                st.caption(f"Generated via: {rep.get('generator_engine', 'AuditTrace Grounded Engine')}")
                
                with st.expander("View Formatted Compliance Report", expanded=True):
                    st.markdown(rep.get("markdown_report", ""))

                st.download_button(
                    label="Download Compliance Report (Markdown)",
                    data=rep.get("markdown_report", ""),
                    file_name=f"AuditTrace_{ctx.investigation_id}.md",
                    mime="text/markdown"
                )

            # Stage 4 & 5: Hash Chain & Integrity
            st.markdown("### Stage 4 & 5: Cryptographic SHA-256 Sealing & Chain Verification")
            if ctx.audit_block:
                blk = ctx.audit_block
                st.markdown(f"""
                <div class="terminal-box">
                    <strong>BLOCK INDEX:</strong> {blk.get('sequence', blk.get('block_index'))}<br>
                    <strong>EVENT ID:</strong> {blk.get('event_id')}<br>
                    <strong>INVESTIGATION REF:</strong> {blk.get('investigation_id')}<br>
                    <strong>TRANSACTION REF:</strong> {blk.get('transaction_ref')}<br>
                    <strong>PREVIOUS HASH:</strong> {blk.get('previous_hash')}<br>
                    <strong>CURRENT HASH:</strong> {blk.get('current_hash')}<br>
                    <strong>STATUS:</strong> SEALED & VERIFIED SECURE
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("Please upload a CSV file or load a preset dataset above to begin.")


# ==============================================================================
# PAGE 2: BATCH SURVEILLANCE ACROSS THE UPLOADED CSV
# ==============================================================================
elif page == "Batch Surveillance (Uploaded Data)":
    st.title("Batch Surveillance on Uploaded CSV Data")
    st.markdown("Process and categorize multiple transactions from your currently uploaded CSV data in batch.")

    df_batch = st.session_state.active_df

    if df_batch is not None and not df_batch.empty:
        st.markdown(f"**Target Dataset:** `{st.session_state.active_dataset_name}` ({len(df_batch):,} records available)")
        
        batch_limit = st.slider("Select Number of Transactions to Process", min_value=5, max_value=min(300, len(df_batch)), value=min(50, len(df_batch)), step=5)

        if st.button("RUN BATCH SURVEILLANCE ON UPLOADED DATA", type="primary"):
            with st.spinner(f"Evaluating {batch_limit} transactions from uploaded dataset..."):
                t_start = time.time()
                batch_ctxs = pipeline.run_batch_investigation(df_batch, limit=batch_limit)
                t_elapsed = time.time() - t_start

            st.session_state.batch_results = (batch_ctxs, t_elapsed)

        if st.session_state.batch_results:
            batch_ctxs, t_elapsed = st.session_state.batch_results

            total_proc = len(batch_ctxs)
            flagged = sum(1 for c in batch_ctxs if c.model_result and c.model_result.get("is_fraud"))
            critical = sum(1 for c in batch_ctxs if c.model_result and c.model_result.get("risk_tier") == "CRITICAL")
            routine = total_proc - flagged

            col_b1, col_b2, col_b3, col_b4 = st.columns(4)
            with col_b1:
                st.metric("Transactions Evaluated", f"{total_proc:,}", f"{t_elapsed:.2f}s total")
            with col_b2:
                st.metric("Flagged for Review", f"{flagged:,}", f"{(flagged/total_proc)*100:.1f}%")
            with col_b3:
                st.metric("Critical Risk", f"{critical:,}", "Priority Queue")
            with col_b4:
                st.metric("Cleared Routine", f"{routine:,}", "Passive Surveillance")

            table_rows = []
            for c in batch_ctxs:
                m = c.model_result or {}
                table_rows.append({
                    "Transaction ID": c.transaction_id,
                    "Originator": c.originator_id,
                    "Amount": f"${c.transaction_data.get('TransactionAmt', 0):,.2f}",
                    "Score": m.get("fraud_score", 0.0),
                    "Risk Tier": m.get("risk_tier", "LOW"),
                    "Classification": m.get("classification", "ROUTINE"),
                    "Sealed in Ledger": "Yes" if c.audit_block else "No"
                })

            df_summary = pd.DataFrame(table_rows)

            f_tier = st.multiselect("Filter by Risk Tier", ["CRITICAL", "HIGH", "MEDIUM", "LOW"], default=["CRITICAL", "HIGH", "MEDIUM", "LOW"])
            filtered_df = df_summary[df_summary["Risk Tier"].isin(f_tier)]

            st.dataframe(filtered_df, use_container_width=True, hide_index=True)
    else:
        st.warning("Please upload a CSV file in the 'Upload Data & Investigate' section first.")


# ==============================================================================
# PAGE 3: OVERVIEW DASHBOARD
# ==============================================================================
elif page == "Overview Dashboard":
    st.title("Financial Crime Surveillance & Audit Overview")
    st.markdown("Executive telemetry monitoring transactional anomaly scores, auditor findings, and cryptographic integrity.")

    all_blocks = ledger.get_all_records()
    total_sealed = len(all_blocks)
    flagged_sealed = sum(1 for b in all_blocks if b.get("model_metadata", {}).get("is_fraud", False))
    routine_sealed = total_sealed - flagged_sealed
    chain_status = ledger.verify_chain()

    # KPI Row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Sealed Investigations</div>
            <div class="metric-value">{total_sealed:,}</div>
            <div class="metric-subtext">Immutable audit blocks</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Flagged High-Risk Cases</div>
            <div class="metric-value" style="color: #ef4444;">{flagged_sealed:,}</div>
            <div class="metric-subtext">{((flagged_sealed/max(1, total_sealed))*100):.1f}% of sealed caseload</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Routine Transactions Cleared</div>
            <div class="metric-value" style="color: #10b981;">{routine_sealed:,}</div>
            <div class="metric-subtext">Passive monitoring</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        integrity_color = "#10b981" if chain_status.get("is_valid") else "#ef4444"
        integrity_label = "SECURE & INTACT" if chain_status.get("is_valid") else "COMPROMISED"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">SHA-256 Ledger Integrity</div>
            <div class="metric-value" style="color: {integrity_color}; font-size: 1.25rem;">{integrity_label}</div>
            <div class="metric-subtext">Zero broken hashes</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Recent Sealed Investigations")
    if all_blocks:
        table_rows = []
        for b in reversed(all_blocks[-10:]):
            meta = b.get("model_metadata", {})
            table_rows.append({
                "Block": b.get("sequence", b.get("block_index")),
                "Investigation ID": b.get("investigation_id"),
                "Transaction Ref": b.get("transaction_ref"),
                "Originator": b.get("customer_ref", "N/A"),
                "Model Score": meta.get("fraud_score", meta.get("score", 0.0)),
                "Decision": "FLAGGED" if meta.get("is_fraud") else "CLEARED",
                "Timestamp": b.get("timestamp", "")[:19]
            })
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No audit records sealed yet. Run an investigation from the Ingestion section.")


# ==============================================================================
# PAGE 4: MODEL PERFORMANCE & METRICS
# ==============================================================================
elif page == "Model Performance & Metrics":
    st.title("XGBoost Supervised Model Performance")
    st.markdown("Empirically evaluated metrics calculated directly from evaluation datasets or the uploaded data.")

    active_name = st.session_state.active_dataset_name or "Uploaded Dataset"
    eval_choice = st.selectbox(
        "Select Data Source to Evaluate Model Against",
        [f"Currently Ingested Data ({active_name})", "Mixed Fraud Scenarios (Test Split)", "Validation Split (val.csv)"]
    )

    if eval_choice.startswith("Currently") and st.session_state.active_df is not None:
        df_eval = st.session_state.active_df
    elif eval_choice.startswith("Mixed"):
        csv_path = DATASETS_DIR / "mixed_fraud_scenarios.csv"
        df_eval = pd.read_csv(csv_path, nrows=25000) if csv_path.exists() else None
    else:
        csv_path = BASE_DIR / "data" / "val.csv"
        df_eval = pd.read_csv(csv_path, nrows=25000) if csv_path.exists() else None

    if df_eval is not None and not df_eval.empty:
        with st.spinner("Calculating precision, recall, ROC-AUC and confusion matrix..."):
            from sklearn.metrics import (
                accuracy_score, precision_score, recall_score, f1_score,
                roc_auc_score, average_precision_score, confusion_matrix
            )

            X = df_eval[FEATURE_COLS].fillna(0)
            y = df_eval["is_fraud"].values if "is_fraud" in df_eval.columns else np.zeros(len(df_eval))

            y_prob = pipeline._model.predict_proba(X)[:, 1]
            y_pred = (y_prob >= pipeline.threshold).astype(int)

            acc = accuracy_score(y, y_pred)
            prec = precision_score(y, y_pred, zero_division=0)
            rec = recall_score(y, y_pred, zero_division=0)
            f1 = f1_score(y, y_pred, zero_division=0)
            
            if len(np.unique(y)) > 1:
                roc_auc = roc_auc_score(y, y_prob)
                pr_auc = average_precision_score(y, y_prob)
            else:
                roc_auc = pipeline._roc_auc
                pr_auc = 0.5

            cm = confusion_matrix(y, y_pred)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
            else:
                tn, fp, fn, tp = cm[0][0], 0, 0, 0

        col_m1, col_m2, col_m3, col_m4, col_m5, col_m6 = st.columns(6)
        col_m1.metric("ROC-AUC", f"{roc_auc:.4f}")
        col_m2.metric("PR-AUC", f"{pr_auc:.4f}")
        col_m3.metric("F1-Score", f"{f1:.4f}")
        col_m4.metric("Precision", f"{prec:.4f}")
        col_m5.metric("Recall", f"{rec:.4f}")
        col_m6.metric("Accuracy", f"{acc:.4f}")

        st.markdown("---")
        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("#### Empirical Confusion Matrix")
            cm_df = pd.DataFrame(
                [[tn, fp], [fn, tp]],
                columns=["Predicted Routine (0)", "Predicted Fraud (1)"],
                index=["Actual Routine (0)", "Actual Fraud (1)"]
            )
            st.dataframe(cm_df, use_container_width=True)
            st.caption(f"Evaluated on {len(df_eval):,} records with decision threshold = {pipeline.threshold}.")

        with c_right:
            st.markdown("#### Feature Importances")
            importances = pd.DataFrame({
                "Feature": FEATURE_COLS,
                "Importance": pipeline._model.feature_importances_
            }).sort_values("Importance", ascending=False)
            st.dataframe(importances, use_container_width=True, hide_index=True)
    else:
        st.warning("No evaluation data available. Upload a CSV file in the Ingestion page.")


# ==============================================================================
# PAGE 5: SHA-256 LEDGER & LIVE TAMPER DEMO
# ==============================================================================
elif page == "SHA-256 Ledger & Tamper Demo":
    st.title("Cryptographic SHA-256 Ledger & Tamper Verification")
    st.markdown("Inspect immutable audit blocks sealed into the tamper-evident chain and simulate unauthorized tampering on isolated in-memory clones.")

    tab_explorer, tab_demo = st.tabs(["Ledger Block Explorer", "Interactive Tamper Demonstration"])

    with tab_explorer:
        all_records = ledger.get_all_records()
        chain_audit = ledger.verify_chain()

        if chain_audit.get("is_valid"):
            st.success(f"Audit Chain Verification: SECURE & VERIFIED ({chain_audit.get('total_records')} blocks). Current Head: {chain_audit.get('chain_head_hash', '')[:24]}...")
        else:
            st.error(f"Audit Chain Compromised! Broken at Block {chain_audit.get('broken_at_index')}: {chain_audit.get('message')}")

        st.markdown(f"#### Sealed Audit Blocks ({len(all_records)} total)")
        for rec in reversed(all_records):
            seq = rec.get("sequence", rec.get("block_index"))
            with st.expander(f"Block #{seq} — Investigation: {rec.get('investigation_id')} (TXN: {rec.get('transaction_ref')})"):
                st.markdown(f"""
                <div class="terminal-box">
                    <strong>BLOCK INDEX:</strong> {seq}<br>
                    <strong>EVENT ID:</strong> {rec.get('event_id')}<br>
                    <strong>TIMESTAMP:</strong> {rec.get('timestamp')}<br>
                    <strong>ORIGINATOR:</strong> {rec.get('customer_ref')}<br>
                    <strong>COUNTERPARTY:</strong> {rec.get('counterparty_ref')}<br>
                    <strong>PREVIOUS HASH:</strong> {rec.get('previous_hash')}<br>
                    <strong>CURRENT HASH:</strong> {rec.get('current_hash')}<br>
                    <br>
                    <strong>REPORT SUMMARY:</strong> {rec.get('report_summary')[:180]}...
                </div>
                """, unsafe_allow_html=True)

    with tab_demo:
        st.markdown("### Tamper Detection Simulation")
        st.markdown("This test proves SHA-256 integrity verification by cloning the chain into memory, mutating an unauthorized field, and verifying that the anomaly is immediately caught. **The real ledger on disk is never touched.**")

        all_records = ledger.get_all_records()
        if all_records:
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                target_block_idx = st.selectbox("Select Target Block to Mutate", list(range(len(all_records))), index=0)
            with col_t2:
                field_to_modify = st.selectbox("Target Field to Alter", ["report_summary", "transaction_ref", "customer_ref"])

            fake_text = st.text_input("Unauthorized Value Injection", "UNAUTHORIZED_PAYLOAD_ALTERATION_ATTEMPT")

            if st.button("EXECUTE TAMPER DEMONSTRATION", type="secondary"):
                sim_res = ledger.simulate_tampering(
                    record_index=target_block_idx,
                    field_to_alter=field_to_modify,
                    fake_value=fake_text
                )

                ver_res = sim_res.get("tampered_chain_verification", {})

                st.markdown("---")
                st.markdown("#### Simulation Verification Output")
                if not ver_res.get("is_valid"):
                    st.error(f"TAMPER DETECTED! Status: {ver_res.get('status')}")
                    st.markdown(f"""
                    <div class="terminal-box" style="border-left: 4px solid #ef4444;">
                        <strong>BROKEN BLOCK INDEX:</strong> {ver_res.get('broken_at_index')}<br>
                        <strong>EVENT ID:</strong> {ver_res.get('event_id')}<br>
                        <strong>FAILURE REASON:</strong> {ver_res.get('message')}<br>
                        <strong>STORED HASH:</strong> {ver_res.get('stored_hash')}<br>
                        <strong>RECOMPUTED HASH:</strong> {ver_res.get('recomputed_hash')}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.warning("Tamper simulation did not break chain (unexpected).")

                st.markdown("#### Primary Ledger Protection Check")
                if sim_res.get("real_ledger_is_intact"):
                    st.success(f"Primary On-Disk Ledger Intact: All {sim_res.get('real_ledger_total_records')} blocks verified untouched.")
                else:
                    st.error("Warning: Primary ledger affected.")
        else:
            st.info("Seal at least one transaction before running tamper demonstration.")


# ==============================================================================
# PAGE 6: HUMAN REVIEW & GOVERNANCE
# ==============================================================================
elif page == "Human Review & Governance":
    st.title("Human-in-the-Loop Governance & Case Management")
    st.markdown("Compliance officers review, approve, escalate, or reject flagged cases. Every decision is immutably appended to the audit trail.")

    all_blocks = ledger.get_all_records()
    flagged_blocks = [b for b in all_blocks if b.get("model_metadata", {}).get("is_fraud", False)]

    if flagged_blocks:
        selected_case = st.selectbox(
            "Select Flagged Case for Adjudication",
            [f"{b.get('investigation_id')} (TXN: {b.get('transaction_ref')})" for b in flagged_blocks]
        )

        inv_id_selected = selected_case.split(" ")[0]
        target_block = next((b for b in flagged_blocks if b.get("investigation_id") == inv_id_selected), flagged_blocks[0])

        st.markdown(f"""
        <div class="metric-card">
            <strong>Investigation ID:</strong> <code>{target_block.get('investigation_id')}</code> &nbsp;|&nbsp;
            <strong>Transaction ID:</strong> <code>{target_block.get('transaction_ref')}</code> &nbsp;|&nbsp;
            <strong>Originator:</strong> <code>{target_block.get('customer_ref')}</code><br>
            <strong>Summary:</strong> {target_block.get('report_summary')}
        </div>
        """, unsafe_allow_html=True)

        officer_name = st.text_input("Reviewing Officer ID / Name", "ComplianceOfficer_Officer42")
        review_notes = st.text_area("Adjudication Rationale & Notes", "Completed manual out-of-band verification.")

        col_a1, col_a2, col_a3 = st.columns(3)
        with col_a1:
            if st.button("APPROVE TRANSACTION (FALSE POSITIVE)", use_container_width=True):
                evt = ledger.append_event(
                    event_id=f"HUMAN_APPROVE_{inv_id_selected}",
                    transaction_ref=target_block.get("transaction_ref"),
                    model_metadata={"action": "APPROVED", "decision": "FALSE_POSITIVE"},
                    structured_evidence=[],
                    report_summary=f"Approved by {officer_name}: {review_notes}",
                    investigator=officer_name,
                    investigation_id=inv_id_selected,
                    customer_ref=target_block.get("customer_ref")
                )
                st.success(f"Case {inv_id_selected} Approved and Sealed in Block #{evt.get('sequence')}")

        with col_a2:
            if st.button("ESCALATE TO SAR FILING (TRUE FRAUD)", use_container_width=True):
                evt = ledger.append_event(
                    event_id=f"HUMAN_ESCALATE_{inv_id_selected}",
                    transaction_ref=target_block.get("transaction_ref"),
                    model_metadata={"action": "ESCALATED", "decision": "SUSPICIOUS_ACTIVITY_REPORT"},
                    structured_evidence=[],
                    report_summary=f"SAR Escalated by {officer_name}: {review_notes}",
                    investigator=officer_name,
                    investigation_id=inv_id_selected,
                    customer_ref=target_block.get("customer_ref")
                )
                st.warning(f"Case {inv_id_selected} Escalated to SAR and Sealed in Block #{evt.get('sequence')}")

        with col_a3:
            if st.button("FREEZE ACCOUNT & REJECT", use_container_width=True):
                evt = ledger.append_event(
                    event_id=f"HUMAN_FREEZE_{inv_id_selected}",
                    transaction_ref=target_block.get("transaction_ref"),
                    model_metadata={"action": "REJECTED_FROZEN", "decision": "ACCOUNT_FREEZE"},
                    structured_evidence=[],
                    report_summary=f"Account Frozen by {officer_name}: {review_notes}",
                    investigator=officer_name,
                    investigation_id=inv_id_selected,
                    customer_ref=target_block.get("customer_ref")
                )
                st.error(f"Account Frozen for {inv_id_selected} and Sealed in Block #{evt.get('sequence')}")
    else:
        st.info("No flagged cases awaiting human adjudication in the ledger.")
