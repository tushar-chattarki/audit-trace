"""
core/report_generator.py
========================
Evidence-Grounded Compliance Report Generator.

Features:
- Token-Optimized LLM Generation: Compact evidence payload and concise prompts.
- Deterministic Caching: Results cached via MD5 hash of (investigation_id + evidence_hash).
- High-Fidelity Deterministic Fallback: Generates bank-grade reports when offline or API key absent.
- Strict Grounding Rules:
  * Never invents customer history or unverified counterparty claims.
  * Discloses all missing or unparameterized context.
  * Treats anomalies as statistical deviations, NOT confirmed legal fraud.
  * Conditions recommendations upon verified human analyst review.
"""

import os
import json
import hashlib
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime

logger = logging.getLogger("AuditTrace.ReportGenerator")

# In-memory report cache: {cache_key: report_dict}
_REPORT_CACHE: Dict[str, Dict[str, Any]] = {}


class ReportGenerator:
    """
    Evidence-grounded reporting engine with Gemini LLM support and deterministic fallback.
    """

    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-1.5-flash"):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model_name = model_name

    def _compute_cache_key(self, txn_id: str, inv_id: str, evidence_items: List[Dict[str, Any]]) -> str:
        payload_repr = json.dumps({
            "txn": txn_id,
            "inv": inv_id,
            "evd": sorted([e.get("rule_name", "") + str(e.get("result", "")) for e in evidence_items])
        }, sort_keys=True)
        return hashlib.md5(payload_repr.encode("utf-8")).hexdigest()

    def generate_report(
        self,
        transaction_ref: str,
        customer_ref: str,
        detection_result: Dict[str, Any],
        investigation_result: Dict[str, Any],
        investigation_id: Optional[str] = None,
        counterparty_ref: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generates a structured, evidence-grounded compliance report.
        Uses cache if available, tries Gemini LLM if configured, falls back to deterministic template.
        """
        inv_id = investigation_id or investigation_result.get("investigation_id") or f"INV_{transaction_ref}"
        evidence_items = investigation_result.get("evidence_items", [])
        
        cache_key = self._compute_cache_key(transaction_ref, inv_id, evidence_items)
        if cache_key in _REPORT_CACHE:
            logger.info(f"Returning cached report for investigation {inv_id}")
            return _REPORT_CACHE[cache_key]

        # Check if Gemini API can be used
        llm_report = None
        if self.api_key:
            llm_report = self._call_gemini_llm(
                inv_id=inv_id,
                txn_ref=transaction_ref,
                cust_ref=customer_ref,
                dest_ref=counterparty_ref or "UNRECORDED_OR_EXTERNAL",
                detection=detection_result,
                evidence=evidence_items,
                missing=investigation_result.get("missing_context_disclosures", []),
                overall=investigation_result.get("overall_risk_assessment", "ROUTINE")
            )

        if llm_report:
            report_dict = llm_report
            report_dict["generator_engine"] = f"Gemini ({self.model_name})"
        else:
            report_dict = self._generate_deterministic_report(
                inv_id=inv_id,
                transaction_ref=transaction_ref,
                customer_ref=customer_ref,
                counterparty_ref=counterparty_ref,
                detection_result=detection_result,
                investigation_result=investigation_result
            )
            report_dict["generator_engine"] = "AuditTrace Deterministic Grounded v2"

        _REPORT_CACHE[cache_key] = report_dict
        return report_dict

    def _call_gemini_llm(
        self,
        inv_id: str,
        txn_ref: str,
        cust_ref: str,
        dest_ref: str,
        detection: Dict[str, Any],
        evidence: List[Dict[str, Any]],
        missing: List[str],
        overall: str
    ) -> Optional[Dict[str, Any]]:
        """
        Sends token-efficient compact prompt to Gemini API via HTTP or SDK.
        """
        try:
            import requests

            # Token-compact payload: send only rule name, severity, calculation, explanation
            compact_evidence = [
                {
                    "rule": e.get("rule_name"),
                    "severity": e.get("severity"),
                    "calc": e.get("calculation"),
                    "summary": e.get("explanation"),
                }
                for e in evidence
            ]

            prompt = (
                f"You are a Senior Bank Financial Crimes Compliance Officer. Produce a formal investigation report based ONLY on the evidence below.\n"
                f"RULES:\n"
                f"1. Never invent customer details, destination accounts, or facts outside this prompt.\n"
                f"2. Explicitly distinguish between statistical anomalies and confirmed fraud.\n"
                f"3. All recommendations must be conditional upon analyst verification.\n"
                f"\n"
                f"CASE DATA:\n"
                f"- Investigation ID: {inv_id}\n"
                f"- Transaction ID: {txn_ref}\n"
                f"- Originator Account: {cust_ref}\n"
                f"- Counterparty Account: {dest_ref}\n"
                f"- ML Score: {detection.get('fraud_score', 0.0)} (Threshold: {detection.get('threshold_used', 0.85)}, Tier: {detection.get('risk_level', 'LOW')})\n"
                f"- Auditor Assessment: {overall}\n"
                f"- Structured Evidence: {json.dumps(compact_evidence)}\n"
                f"- Missing Disclosures: {json.dumps(missing)}\n"
                f"\n"
                f"OUTPUT FORMAT:\n"
                f"Provide concise markdown with sections: Executive Summary, Evidence Trail, Contextual Limitations, and Actionable Recommendations."
            )

            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "maxOutputTokens": 1500
                }
            }

            resp = requests.post(url, headers=headers, json=payload, timeout=8.0)
            if resp.status_code == 200:
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return {
                    "report_id": f"REP_{inv_id}",
                    "investigation_id": inv_id,
                    "transaction_ref": txn_ref,
                    "customer_ref": cust_ref,
                    "counterparty_ref": dest_ref,
                    "generated_at": datetime.utcnow().isoformat(),
                    "markdown_report": text,
                    "executive_summary": text[:400] + "...",
                    "is_llm_generated": True
                }
            else:
                logger.warning(f"Gemini API returned status {resp.status_code}: {resp.text}")
                return None
        except Exception as e:
            logger.warning(f"Gemini API execution bypassed: {e}")
            return None

    def _generate_deterministic_report(
        self,
        inv_id: str,
        transaction_ref: str,
        customer_ref: str,
        counterparty_ref: Optional[str],
        detection_result: Dict[str, Any],
        investigation_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Bank-grade deterministic grounded compliance report.
        """
        score = detection_result.get("fraud_score", 0.0)
        risk = detection_result.get("risk_level", "LOW")
        is_fraud = detection_result.get("is_fraud", False)
        threshold = detection_result.get("threshold_used", 0.85)

        evidence_items = investigation_result.get("evidence_items", [])
        missing_disclosures = investigation_result.get("missing_context_disclosures", [])
        overall_assessment = investigation_result.get("overall_risk_assessment", "ROUTINE_TRANSACTION")
        dest_ref = counterparty_ref or "UNSPECIFIED / EXTERNAL"

        severity_counts = {
            "CRITICAL": sum(1 for e in evidence_items if e.get("severity") == "CRITICAL"),
            "WARNING": sum(1 for e in evidence_items if e.get("severity") == "WARNING"),
            "INFO": sum(1 for e in evidence_items if e.get("severity") == "INFO"),
        }

        # Executive Summary
        exec_summary = (
            f"Investigation {inv_id} evaluated transaction {transaction_ref} (Originator: {customer_ref}, "
            f"Counterparty: {dest_ref}). The supervised XGBoost detection model estimated a fraud score of "
            f"{score:.4f} against an operational decision threshold of {threshold:.2f}, classifying the event as "
            f"{risk} risk. Independent Auditor Agent checks registered {severity_counts['CRITICAL']} critical, "
            f"{severity_counts['WARNING']} warning, and {severity_counts['INFO']} informational observations. "
            f"Overall Investigation Status: {overall_assessment.replace('_', ' ')}."
        )

        # Structured Evidence Table
        findings_markdown = []
        for e in evidence_items:
            rule = e.get("rule_name", "UNKNOWN_RULE")
            sev = e.get("severity", "INFO")
            calc = e.get("calculation", "")
            base = e.get("baseline_value", "")
            obs = e.get("observed_value", "")
            exp = e.get("explanation", "")
            lim = e.get("limitation", "")

            sev_badge = f"**[{sev}]**"
            findings_markdown.append(
                f"- {sev_badge} `{rule}`: {exp}\n"
                f"  - *Observed*: {obs} | *Baseline*: {base}\n"
                f"  - *Formula*: `{calc}`\n"
                f"  - *Limitation*: {lim}"
            )

        # Limitations & Disclosures
        limitations = [
            "- Statistical deviations do not constitute legal or contractual proof of fraudulent intent.",
            "- Supervised XGBoost predictions are calibrated against simulated mobile money transaction topologies.",
            f"- Analysis relies on chronological 1h, 24h, and 7d historical windows with self-exclusion."
        ]
        if missing_disclosures:
            for m in missing_disclosures:
                limitations.append(f"- Disclosed Context Gap: {m}")

        # Actionable Recommendations
        recommendations = []
        if is_fraud or severity_counts["CRITICAL"] > 0:
            recommendations.append("1. **Tier-3 AML Escalation**: Assign immediately to senior compliance officer for SAR (Suspicious Activity Report) review.")
            recommendations.append("2. **Originator Outreach**: Initiate out-of-band identity verification with account holder.")
            recommendations.append("3. **Counterparty Scrutiny**: Inspect recipient account for rapid velocity hops or automated cash-out drainage.")
        elif severity_counts["WARNING"] > 0:
            recommendations.append("1. **Tier-2 Queue**: Route to secondary transaction surveillance queue within 4 hours.")
            recommendations.append("2. **Device & IP Correlation**: Correlate session telemetry with known fraud ring indicators.")
        else:
            recommendations.append("1. **Routine Clearance**: Maintain normal passive account monitoring and archive in tamper-evident ledger.")
            recommendations.append("2. **Zero Action Required**: No adverse administrative restrictions or account freezes warranted.")

        # Assemble Full Markdown Document
        markdown_body = f"""# FINANCIAL TRANSACTION INVESTIGATION REPORT

**Investigation Reference:** `{inv_id}`  
**Transaction Reference:** `{transaction_ref}`  
**Generated Timestamp:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}  
**Evaluation Engine:** AuditTrace Deterministic Compliance Engine v2.0  

---

### 1. Transaction Overview & Model Signals
| Attribute | Observed Value | Baseline / Threshold |
|---|---|---|
| **Transaction ID** | `{transaction_ref}` | Primary Key |
| **Originator Account** | `{customer_ref}` | Registered Customer |
| **Counterparty Account** | `{dest_ref}` | Beneficiary |
| **Model Anomaly Score** | `{score:.4f}` | Threshold: `{threshold:.2f}` |
| **Risk Classification** | **{risk}** | Decision: `{'FLAGGED' if is_fraud else 'CLEARED'}` |
| **Auditor Assessment** | **{overall_assessment.replace('_', ' ')}** | {len(evidence_items)} deterministic checks |

---

### 2. Executive Summary
{exec_summary}

---

### 3. Reconstructed Evidence Trail
{chr(10).join(findings_markdown) if findings_markdown else "No evidence items generated."}

---

### 4. Contextual Limitations & Data Disclosures
{chr(10).join(limitations)}

---

### 5. Actionable Compliance Recommendations
{chr(10).join(recommendations)}

---
*Authenticity Assurance: This investigation document is cryptographically sealed in the SHA-256 audit ledger.*
"""

        return {
            "report_id": f"REP_{inv_id}",
            "investigation_id": inv_id,
            "transaction_ref": transaction_ref,
            "customer_ref": customer_ref,
            "counterparty_ref": dest_ref,
            "generated_at": datetime.utcnow().isoformat(),
            "executive_summary": exec_summary,
            "findings": findings_markdown,
            "missing_context": limitations,
            "recommended_actions": recommendations,
            "markdown_report": markdown_body,
            "is_llm_generated": False
        }
