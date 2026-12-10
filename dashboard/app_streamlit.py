"""Streamlit workspace for investigating transactions and reviewing the audit trail."""

import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.hash_chain import AuditChainLedger
from core.investigation import FEATURE_COLS, InvestigationPipeline, prepare_and_enrich_csv

DATASETS_DIR = BASE_DIR / "data" / "datasets"
SAMPLES = {
    "High-value transfers": "high_value_anomalies.csv",
    "High-frequency activity": "high_frequency_anomalies.csv",
    "Night-time transactions": "night_transactions.csv",
    "Mixed fraud scenarios": "mixed_fraud_scenarios.csv",
    "Routine transactions": "normal_transactions.csv",
}
FEATURE_LABELS = {
    "TransactionAmt": "Transaction amount",
    "txn_count_1h": "Transaction count · 1 hour",
    "txn_count_24h": "Transaction count · 24 hours",
    "txn_count_7d": "Transaction count · 7 days",
    "avg_amt_1h": "Average amount · 1 hour",
    "avg_amt_24h": "Average amount · 24 hours",
    "avg_amt_7d": "Average amount · 7 days",
    "max_amt_24h": "Highest amount · 24 hours",
    "amount_zscore_24h": "Amount z-score · 24 hours",
    "velocity_risk": "Transaction velocity score",
    "is_night_txn": "Night-time transaction",
}
RULE_LABELS = {
    "AMOUNT_SPIKE_24H": "Amount compared with the daily average",
    "STATISTICAL_ZSCORE_OUTLIER": "Amount deviation",
    "HISTORICAL_MAX_AMOUNT_BREACH": "Amount compared with the daily maximum",
    "HIGH_FREQUENCY_BURST": "Transaction frequency",
    "OFF_HOURS_ACTIVITY": "Time of day",
    "COMPOSITE_VELOCITY_RISK": "Transaction velocity",
    "ML_DETECTION_BOUNDARY_SIGNAL": "Model threshold check",
}
REVIEW_ACTIONS = {
    "Clear as a false positive": ("APPROVE", "APPROVED", "FALSE_POSITIVE"),
    "Escalate for suspicious activity review": ("ESCALATE", "ESCALATED", "SUSPICIOUS_ACTIVITY_REPORT"),
    "Record an account freeze": ("FREEZE", "REJECTED_FROZEN", "ACCOUNT_FREEZE"),
}
ACTION_LABELS = {
    "APPROVED": "Cleared by reviewer",
    "ESCALATED": "Escalated by reviewer",
    "REJECTED_FROZEN": "Account freeze recorded",
}

st.set_page_config(page_title="AuditTrace", layout="wide", initial_sidebar_state="collapsed")
st.html("""
<style>
.stMainBlockContainer {
    max-width: 74rem;
    padding: 2.5rem 3rem 4rem;
}
.audit-wordmark {
    color: #182429;
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    margin: 0;
}
.st-key-audit_nav {
    border-bottom: 1px solid #d9e1e2;
    margin-bottom: 0.5rem;
    padding: 0 0 0.3rem;
}
.st-key-audit_nav [data-testid="stButtonGroup"] {
    margin: 0;
}
.st-key-audit_nav button {
    border-color: transparent;
    font-weight: 600;
}
.st-key-audit_nav button[aria-pressed="true"] {
    color: #174b44;
    background: #e6efec;
    border-color: #bbd2c9;
}
.stMainBlockContainer h1 {
    font-size: clamp(1.9rem, 4vw, 2.6rem);
    letter-spacing: -0.035em;
    line-height: 1.15;
    padding: 0;
}
.stMainBlockContainer h2 {
    font-size: 1.25rem;
    letter-spacing: -0.015em;
    padding: 0;
}
.stMainBlockContainer h3 {
    font-size: 1.05rem;
}
.stMainBlockContainer [data-testid="stCaptionContainer"] {
    color: #4d605e;
    opacity: 1;
}
.st-key-active_data { background: #f4f7f6; }
.st-key-active_data p, .st-key-transaction_details p { overflow-wrap: anywhere; }
.st-key-transaction_details [data-testid="stMarkdownContainer"] p { margin: 0; }
.stMainBlockContainer button:focus-visible {
    outline: 2px solid #21665a;
    outline-offset: 2px;
}
@media (max-width: 760px) {
    .stMainBlockContainer { padding: 2.5rem 1.25rem 3rem; }
}
@media (max-width: 560px) {
    .stMainBlockContainer { padding-inline: 1rem; }
    .st-key-audit_nav button { min-height: 2.75rem; }
    .stMainBlockContainer [data-testid="stHorizontalBlock"] {
        flex-direction: column;
        gap: 0.75rem;
    }
    .stMainBlockContainer [data-testid="stColumn"] {
        flex: 0 0 auto;
        width: 100%;
    }
}
</style>
""")

logger = logging.getLogger(__name__)


@st.cache_resource
def get_pipeline():
    return InvestigationPipeline(ledger=AuditChainLedger())


def show_heading(title, description=None):
    st.title(title, anchor=False)
    if description:
        st.caption(description)


def set_dataset(data, name):
    st.session_state.active_data = prepare_and_enrich_csv(data)
    st.session_state.dataset_name = name
    st.session_state.pop("transaction_choice", None)
    st.session_state.pop("current_investigation", None)
    st.session_state.pop("batch_results", None)
    st.session_state.pop("batch_size", None)


def load_uploaded_dataset():
    upload = st.session_state.get("transaction_upload")
    if upload is None:
        st.session_state.pop("upload_error", None)
        return

    try:
        data = pd.read_csv(upload)
        if data.empty:
            st.session_state.upload_error = "This file has no transactions."
            return
        if not any(name.lower() in {"transactionamt", "amount", "txn_amt", "val"} for name in data):
            st.session_state.upload_error = "Include a transaction amount column, such as Amount."
            return
        set_dataset(data, upload.name)
        st.session_state.pop("upload_error", None)
    except (ValueError, TypeError, OSError):
        logger.exception("Could not load the transaction CSV")
        st.session_state.upload_error = "Could not read this CSV. Check its format and try again."


def show_dataset(data, name, *, editable=False):
    with st.container(border=True, key="active_data"):
        st.caption("Active dataset")
        st.text(f"{name} · {len(data):,} transactions" if data is not None else "No dataset loaded")
        if editable:
            with st.expander("Change data source"):
                sample = st.selectbox("Sample dataset", SAMPLES)
                if st.button("Load sample"):
                    set_dataset(pd.read_csv(DATASETS_DIR / SAMPLES[sample]), sample)
                    st.session_state.pop("upload_error", None)
                    st.rerun()
                st.file_uploader(
                    "Or upload a transaction CSV",
                    type="csv",
                    key="transaction_upload",
                    on_change=load_uploaded_dataset,
                )
                if error := st.session_state.get("upload_error"):
                    st.error(error)


def show_investigation(context):
    st.header("Investigation result", anchor=False)
    st.caption(f"Investigation {context.investigation_id} · Transaction {context.transaction_id}")

    model = context.model_result or {}
    if "fraud_score" in model and not model.get("error"):
        score, threshold, risk = st.columns(3)
        score.metric("Risk score", f"{model['fraud_score']:.3f}")
        threshold.metric("Review threshold", f"{model['threshold_used']:.2f}")
        risk.metric("Risk tier", model["risk_tier"].title())
        if model.get("is_fraud"):
            st.warning("Flagged for review")
        else:
            st.caption("Score below review threshold")

    if context.errors:
        st.error("Some investigation steps failed. Available results are shown below.")
        with st.expander("Error details"):
            for error in context.errors:
                st.text(error)

    if context.evidence:
        st.subheader("Evidence", anchor=False)
        severity = {"CRITICAL": "Critical", "WARNING": "Warning", "INFO": "Information"}
        priority = {level: index for index, level in enumerate(severity)}
        ordered = sorted(context.evidence, key=lambda item: priority.get(item.get("severity"), len(priority)))
        for item in ordered:
            name = RULE_LABELS.get(item["rule_name"], "Additional check")
            level = severity.get(item.get("severity"), "Information")
            with st.expander(f"{name} · {level}"):
                st.text(item["explanation"])
                st.text(f"Observed: {item['observed_value']} · Baseline: {item['baseline_value']}")
                st.code(item["calculation"], language=None, wrap_lines=True)
                if item.get("limitation"):
                    st.caption(item["limitation"])

    if report := (context.compliance_report or {}).get("markdown_report"):
        for field, label in {**RULE_LABELS, **FEATURE_LABELS}.items():
            report = report.replace(field, label)
        with st.expander("Compliance report"):
            st.download_button(
                "Download report",
                report,
                file_name=f"AuditTrace_{context.investigation_id}.md",
                mime="text/markdown",
            )
            st.markdown(report)

    if block := context.audit_block:
        st.caption(f"Recorded in audit block {block.get('sequence', block.get('block_index'))}.")


def investigation_page(pipeline, data, name):
    show_heading("Investigate a transaction", "Choose a transaction to score and record its findings in the audit ledger.")
    show_dataset(data, name, editable=True)
    if data is None or data.empty:
        st.info("Load a sample or upload a CSV to start.")
        return

    st.header("Transaction", anchor=False)
    controls, details = st.columns([1, 1.3], gap="medium", vertical_alignment="center")
    with controls:
        index = st.selectbox(
            "Transaction ID",
            range(len(data)),
            format_func=lambda position: data["transaction_id"].iat[position],
            key="transaction_choice",
        )

    row = data.iloc[index]
    with details, st.container(border=True, key="transaction_details"):
        transaction_type = row.get("type")
        amount = f"${row['TransactionAmt']:,.2f}"
        if pd.notna(transaction_type):
            amount = f"{amount} · {str(transaction_type).replace('_', ' ').title()}"
        st.text(amount)
        st.text(f"{row['customer_id']} → {row['merchant_id']}")
        timestamp = pd.to_datetime(row["timestamp"], errors="coerce")
        if pd.notna(timestamp):
            st.caption(timestamp.strftime("%d %b %Y, %H:%M"))

    if st.button("Run investigation", type="primary"):
        with st.spinner("Running investigation…"):
            context = pipeline.create_context(row.to_dict())
            st.session_state.current_investigation = (index, pipeline.run_full_investigation(context))

    result = st.session_state.get("current_investigation")
    if result and result[0] == index:
        st.divider()
        show_investigation(result[1])

    with st.expander("Preview transactions", expanded=result is None):
        fields = {
            "transaction_id": "Transaction ID",
            "timestamp": "Time",
            "type": "Type",
            "TransactionAmt": "Amount",
            "customer_id": "Sender",
            "merchant_id": "Recipient",
        }
        columns = [field for field in fields if field in data]
        preview = data.loc[:, columns].head(100).rename(columns=fields)
        if "Type" in preview:
            preview["Type"] = preview["Type"].astype("string").str.replace("_", " ").str.title()
        if len(data) > len(preview):
            st.caption(f"Showing the first {len(preview):,} transactions")
        st.dataframe(
            preview,
            hide_index=True,
            height=278,
            column_config={"Amount": st.column_config.NumberColumn(format="dollar", step=0.01)},
        )


def batch_page(pipeline, data, name):
    show_heading("Batch review", "Score the first rows of the active dataset and filter the results.")
    show_dataset(data, name)
    if data is None or data.empty:
        st.info("Load a dataset on the Investigation page.")
        return

    limit = min(300, len(data))
    with st.form("batch_review"):
        size = st.number_input("Transactions to score", min_value=1, max_value=limit, value=min(50, limit), key="batch_size")
        run = st.form_submit_button("Run batch review", type="primary")
    if run:
        with st.spinner(f"Scoring {size:,} transactions…"):
            st.session_state.batch_results = pipeline.run_batch_investigation(data, limit=size)

    if not (results := st.session_state.get("batch_results")):
        return

    rows = []
    for context in results:
        result = context.model_result or {}
        failed = "fraud_score" not in result or bool(result.get("error"))
        rows.append({
            "Transaction ID": context.transaction_id,
            "Sender": context.originator_id,
            "Amount": context.transaction_data.get("TransactionAmt", 0),
            "Risk score": None if failed else result["fraud_score"],
            "Risk tier": "Unavailable" if failed else result["risk_tier"].title(),
            "Result": "Scoring failed" if failed else "Flagged" if result["is_fraud"] else "Below threshold",
            "Audit block": context.audit_block.get("sequence") if context.audit_block else None,
        })

    table = pd.DataFrame(rows)
    st.header("Results", anchor=False)
    st.caption(f"{table['Result'].eq('Flagged').sum():,} flagged out of {len(table):,} transactions reviewed")
    filters = {status: ("Result", status) for status in ("Flagged", "Below threshold", "Scoring failed")}
    filters.update({f"{tier} risk": ("Risk tier", tier) for tier in ("Critical", "High", "Medium", "Low")})
    filter_option = st.selectbox("Show results", ["All transactions", *filters], width=480)
    visible = table
    if filter_option in filters:
        column, value = filters[filter_option]
        visible = table.loc[table[column] == value]
    if visible.empty:
        st.info("No transactions match this filter.")
    else:
        st.dataframe(visible, hide_index=True, column_config={
            "Amount": st.column_config.NumberColumn(format="dollar", step=0.01),
            "Risk score": st.column_config.NumberColumn(format="%.3f"),
        })


def model_page(pipeline, data, name):
    from sklearn.metrics import (
        accuracy_score, average_precision_score, confusion_matrix,
        f1_score, precision_score, recall_score, roc_auc_score,
    )

    show_heading("Model evaluation", "Compare XGBoost predictions with known fraud labels.")
    sources = {"Mixed fraud sample": DATASETS_DIR / SAMPLES["Mixed fraud scenarios"]}
    validation = BASE_DIR / "data" / "val.csv"
    if validation.exists():
        sources["Validation split"] = validation
    active = "Active dataset"
    choices = [*sources, active] if data is not None else list(sources)
    source = st.selectbox("Evaluation dataset", choices, width=480)
    if source == active:
        evaluated = data
        st.caption(name)
    else:
        evaluated = pd.read_csv(sources[source], nrows=25_000)

    if "is_fraud" not in evaluated:
        st.info("This dataset needs a fraud label column with 0 for routine and 1 for fraud.")
        return

    labels = pd.to_numeric(evaluated["is_fraud"], errors="coerce")
    valid = labels.isin([0, 1])
    if not valid.any():
        st.info("This dataset has no valid fraud labels to evaluate.")
        return

    model = pipeline._model
    if model is None:
        st.error("The model could not be loaded.")
        return

    y = labels[valid].astype(int)
    scores = model.predict_proba(evaluated.loc[valid, FEATURE_COLS].fillna(0))[:, 1]
    predicted = scores >= pipeline.threshold
    st.caption(f"{len(y):,} labeled transactions · Review threshold {pipeline.threshold:.2f}")
    if not valid.all():
        st.caption(f"Skipped {(~valid).sum():,} rows with missing or invalid labels.")

    st.header("Classification metrics", anchor=False)
    primary = st.columns(3)
    primary[0].metric("Precision", f"{precision_score(y, predicted, zero_division=0):.1%}")
    primary[1].metric("Recall", f"{recall_score(y, predicted, zero_division=0):.1%}")
    primary[2].metric("F1 score", f"{f1_score(y, predicted, zero_division=0):.3f}")
    with st.expander("Additional metrics"):
        st.text(f"Accuracy: {accuracy_score(y, predicted):.1%}")
        if y.nunique() > 1:
            st.text(f"ROC AUC: {roc_auc_score(y, scores):.3f} · Average precision: {average_precision_score(y, scores):.3f}")
        else:
            st.caption("ROC AUC and average precision require both fraud and routine examples.")

    left, right = st.columns(2, gap="medium")
    with left:
        st.subheader("Confusion matrix", anchor=False)
        matrix = confusion_matrix(y, predicted, labels=[0, 1])
        st.dataframe(pd.DataFrame(matrix, columns=["Below threshold", "Flagged"], index=["Actual routine", "Actual fraud"]))
    with right:
        st.subheader("Model features", anchor=False)
        importance = pd.DataFrame({
            "Feature": [FEATURE_LABELS[feature] for feature in FEATURE_COLS],
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=False)
        st.dataframe(importance, hide_index=True, column_config={
            "Importance": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
        })


def block_number(block):
    return block.get("sequence", block.get("block_index"))


def block_label(block):
    return f"Block {block_number(block)} · {block.get('transaction_ref', 'Unknown transaction')}"


def ledger_page(ledger):
    show_heading("Audit ledger", "Inspect recorded investigations and verify the SHA-256 chain.")
    records = ledger.get_all_records()
    if not records:
        st.info("Run an investigation to create the first audit block.")
        return

    integrity = ledger.verify_chain(records)
    if integrity["is_valid"]:
        st.success(f"Integrity check passed for {len(records):,} blocks.")
    else:
        st.error(f"Integrity check failed at block {integrity.get('broken_at_index')}.")
        st.text(integrity.get("message", ""))

    activity, simulation = st.tabs(["Activity", "Tamper test"])
    with activity:
        rows = []
        for block in reversed(records):
            metadata = block.get("model_metadata") or {}
            outcome = ACTION_LABELS.get(metadata.get("action"))
            if outcome is None:
                if metadata.get("error"):
                    outcome = "Scoring failed"
                elif "is_fraud" in metadata:
                    outcome = "Flagged" if metadata["is_fraud"] else "Below threshold"
                else:
                    outcome = "Recorded"
            rows.append({
                "Block": block_number(block),
                "Transaction ID": block.get("transaction_ref"),
                "Investigation ID": block.get("investigation_id"),
                "Result": outcome,
                "Recorded (UTC)": str(block.get("timestamp", ""))[:19].replace("T", " "),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=320)
        with st.expander("Inspect a block"):
            index = st.selectbox("Audit block", reversed(range(len(records))), format_func=lambda i: block_label(records[i]))
            block = records[index]
            st.text(f"Event: {block.get('event_id') or 'Unavailable'}")
            if block.get("customer_ref") and block.get("counterparty_ref"):
                st.text(f"{block['customer_ref']} → {block['counterparty_ref']}")
            if summary := block.get("report_summary"):
                st.text(summary)
            for key, label in (("previous_hash", "Previous hash"), ("current_hash", "Block hash")):
                st.caption(label)
                st.code(block.get(key) or "Unavailable", language=None, wrap_lines=True)

    with simulation:
        st.caption("Change a field in a temporary copy and compare the verification result with the live ledger.")
        fields = {"report_summary": "Report summary", "transaction_ref": "Transaction ID", "customer_ref": "Sender"}
        with st.form("tamper_test"):
            index = st.selectbox("Block to test", range(len(records)), format_func=lambda i: block_label(records[i]))
            field = st.selectbox("Field to change", fields, format_func=fields.__getitem__)
            replacement = st.text_input("Replacement value", "Example change")
            run = st.form_submit_button("Run tamper test", type="primary")

        if run:
            result = ledger.simulate_tampering(index, field, replacement)
            check = result.get("tampered_chain_verification", {})
            if check.get("is_valid"):
                st.warning("The copied ledger passed verification. Try changing the field to a different value.")
            elif check:
                st.warning(f"The copied ledger failed verification at block {check['broken_at_index']}.")
                with st.expander("Verification details"):
                    st.text(check.get("message", ""))
                    for key, label in (("stored_hash", "Stored hash"), ("recomputed_hash", "Recomputed hash")):
                        if check.get(key):
                            st.caption(label)
                            st.code(check[key], language=None, wrap_lines=True)
            elif result.get("error"):
                st.error(result["error"])
            if result.get("real_ledger_is_intact"):
                st.caption("Live ledger integrity still passes.")


def case_review_page(ledger):
    show_heading("Case review", "Record a decision for a flagged transaction in the audit ledger.")
    if message := st.session_state.pop("saved_review", None):
        st.success(message)

    records = ledger.get_all_records()
    reviewed = {
        block.get("investigation_id")
        for block in records
        if (block.get("model_metadata") or {}).get("action") in ACTION_LABELS
    }
    pending = [
        block for block in reversed(records)
        if (block.get("model_metadata") or {}).get("is_fraud")
        and block.get("investigation_id") not in reviewed
    ]
    if not pending:
        st.info("No flagged cases are awaiting review.")
        return

    st.caption(f"{len(pending):,} cases awaiting review")
    index = st.selectbox("Flagged transaction", range(len(pending)), format_func=lambda i: block_label(pending[i]))
    block = pending[index]
    investigation_id = block.get("investigation_id")
    st.text(f"Investigation {investigation_id or 'unavailable'}")
    if summary := block.get("report_summary"):
        with st.expander("Investigation summary"):
            st.text(summary)

    with st.form(f"review_{block_number(block)}"):
        reviewer = st.text_input("Reviewer name or ID")
        decision = st.selectbox("Decision", REVIEW_ACTIONS, index=None, placeholder="Choose a decision")
        notes = st.text_area("Reason for decision")
        save = st.form_submit_button("Save decision", type="primary")
    if save:
        if not reviewer.strip() or not decision or not notes.strip():
            st.error("Enter a reviewer, choose a decision, and provide a reason.")
            return
        event, action, code = REVIEW_ACTIONS[decision]
        entry = ledger.append_event(
            event_id=f"HUMAN_{event}_{investigation_id}",
            transaction_ref=block.get("transaction_ref"),
            model_metadata={"action": action, "decision": code},
            structured_evidence=[],
            report_summary=f"{ACTION_LABELS[action]}: {notes.strip()}",
            investigator=reviewer.strip(),
            investigation_id=investigation_id,
            customer_ref=block.get("customer_ref"),
        )
        st.session_state.saved_review = f"Decision recorded in audit block {block_number(entry)}."
        st.rerun()


if "active_data" not in st.session_state:
    default = next(iter(SAMPLES))
    default_path = DATASETS_DIR / SAMPLES[default]
    if default_path.exists():
        set_dataset(pd.read_csv(default_path), default)

st.html('<p class="audit-wordmark">AuditTrace</p>')
pages = ["Investigation", "Batch review", "Model evaluation", "Audit ledger", "Case review"]
with st.container(key="audit_nav"):
    page = st.segmented_control("Workspace", pages, default=pages[0], required=True, label_visibility="collapsed")

pipeline = get_pipeline()
active_data = st.session_state.get("active_data")
dataset_name = st.session_state.get("dataset_name")

if page == "Investigation":
    investigation_page(pipeline, active_data, dataset_name)
elif page == "Batch review":
    batch_page(pipeline, active_data, dataset_name)
elif page == "Model evaluation":
    model_page(pipeline, active_data, dataset_name)
elif page == "Audit ledger":
    ledger_page(pipeline.ledger)
elif page == "Case review":
    case_review_page(pipeline.ledger)
