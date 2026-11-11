"""
core/hash_chain.py
==================
Tamper-Evident Audit Trail using Cryptographic SHA-256 Chaining.

Key Capabilities:
- Canonical JSON serialization (sorted keys, strict separators, UTF-8 encoding).
- Sequential block linking: H_i = SHA-256(Canonical(Payload_i) + H_{i-1}).
- Genesis Block anchoring with defined genesis hash: "0" * 64.
- Immutable append-only disk ledger (JSON Lines format).
- Complete verification: detects content modification, deletion, reordering, and link breaks.
- Safe Tamper Demonstration: Operates strictly on in-memory deep clones, leaving the primary ledger untouched.
"""

import os
import json
import copy
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional

GENESIS_HASH = "0" * 64


class AuditRecord:
    @staticmethod
    def canonical_bytes(data: Dict[str, Any]) -> bytes:
        """
        Produces a byte-stable, deterministic JSON representation.
        Ensures identical hashing across architectures, platforms, and Python versions.
        """
        canonical_str = json.dumps(
            data,
            sort_keys=True,
            separators=(',', ':'),
            ensure_ascii=False,
            default=str
        )
        return canonical_str.encode('utf-8')

    @staticmethod
    def compute_hash(event_data: Dict[str, Any], previous_hash: str) -> str:
        """
        Computes SHA-256 over: canonical_bytes(event_data) + previous_hash.encode('utf-8')
        """
        hasher = hashlib.sha256()
        hasher.update(AuditRecord.canonical_bytes(event_data))
        hasher.update(previous_hash.encode('utf-8'))
        return hasher.hexdigest()


class AuditChainLedger:
    """
    Manages append-only tamper-evident audit records linked with SHA-256.
    """

    def __init__(self, storage_path: Optional[Path] = None):
        if storage_path is None:
            base_dir = Path(__file__).resolve().parent.parent
            storage_path = base_dir / "data" / "audit_chain.jsonl"
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_file()

    def _ensure_file(self):
        if not self.storage_path.exists():
            self.storage_path.touch()

    def get_all_records(self) -> List[Dict[str, Any]]:
        records = []
        if not self.storage_path.exists():
            return records
        with open(self.storage_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return records

    def get_latest_record(self) -> Optional[Dict[str, Any]]:
        records = self.get_all_records()
        return records[-1] if records else None

    def append_event(
        self,
        event_id: str,
        transaction_ref: str,
        model_metadata: Dict[str, Any],
        structured_evidence: List[Dict[str, Any]],
        report_summary: str,
        investigator: str = "AuditTrace_Pipeline_v2",
        investigation_id: Optional[str] = None,
        customer_ref: Optional[str] = None,
        counterparty_ref: Optional[str] = None,
        timestamp: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Constructs and seals a new cryptographic block onto the persistent chain.
        """
        records = self.get_all_records()
        sequence = len(records)
        previous_hash = records[-1]["current_hash"] if records else GENESIS_HASH

        if timestamp is None:
            timestamp = datetime.utcnow().isoformat()

        inv_id = investigation_id or f"INV_{transaction_ref}"

        # Core payload hashed into the chain (excludes previous_hash and current_hash to prevent circular dependency)
        payload = {
            "sequence": sequence,
            "block_index": sequence,
            "event_id": event_id,
            "investigation_id": inv_id,
            "transaction_ref": transaction_ref,
            "transaction_id": transaction_ref,
            "customer_ref": customer_ref or "UNKNOWN",
            "counterparty_ref": counterparty_ref or "UNKNOWN",
            "investigator": investigator,
            "timestamp": timestamp,
            "model_metadata": model_metadata,
            "structured_evidence": structured_evidence,
            "report_summary": report_summary,
        }

        current_hash = AuditRecord.compute_hash(payload, previous_hash)

        record_entry = {
            **payload,
            "previous_hash": previous_hash,
            "current_hash": current_hash,
        }

        # Atomic append to disk ledger
        with open(self.storage_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record_entry, ensure_ascii=False) + "\n")

        return record_entry

    def verify_chain(self, records: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Validates the complete chain from Genesis to Head.
        Checks:
        1. Sequence continuity and monotonicity.
        2. Correct previous_hash linkage against previous block's current_hash.
        3. Deterministic recalculation of SHA-256 current_hash over payload.
        """
        if records is None:
            records = self.get_all_records()

        if not records:
            return {
                "is_valid": True,
                "total_records": 0,
                "status": "EMPTY_CHAIN",
                "message": "Audit chain contains 0 blocks. System ready."
            }

        expected_prev = GENESIS_HASH

        for idx, rec in enumerate(records):
            seq = rec.get("sequence", rec.get("block_index"))
            prev_hash = rec.get("previous_hash")
            cur_hash = rec.get("current_hash")

            # Check 1: Sequence continuity (detects deletions, gaps, or reordering)
            if seq != idx:
                return {
                    "is_valid": False,
                    "total_records": len(records),
                    "broken_at_index": idx,
                    "event_id": rec.get("event_id"),
                    "transaction_id": rec.get("transaction_id", rec.get("transaction_ref")),
                    "status": "SEQUENCE_OR_REORDER_ANOMALY",
                    "message": f"Block order corrupted at position {idx}: expected sequence {idx}, found {seq}."
                }

            # Check 2: Previous hash link integrity
            if prev_hash != expected_prev:
                return {
                    "is_valid": False,
                    "total_records": len(records),
                    "broken_at_index": idx,
                    "event_id": rec.get("event_id"),
                    "transaction_id": rec.get("transaction_id", rec.get("transaction_ref")),
                    "status": "PREVIOUS_HASH_MISMATCH",
                    "message": f"Cryptographic link severed at block {idx}. Expected previous hash '{expected_prev[:16]}...', found '{prev_hash[:16]}...'."
                }

            # Check 3: Current hash recomputation
            # Reconstruct exact payload that was hashed
            payload = {
                "sequence": rec.get("sequence", idx),
                "block_index": rec.get("block_index", idx),
                "event_id": rec.get("event_id"),
                "investigation_id": rec.get("investigation_id"),
                "transaction_ref": rec.get("transaction_ref"),
                "transaction_id": rec.get("transaction_id", rec.get("transaction_ref")),
                "customer_ref": rec.get("customer_ref", "UNKNOWN"),
                "counterparty_ref": rec.get("counterparty_ref", "UNKNOWN"),
                "investigator": rec.get("investigator"),
                "timestamp": rec.get("timestamp"),
                "model_metadata": rec.get("model_metadata"),
                "structured_evidence": rec.get("structured_evidence"),
                "report_summary": rec.get("report_summary"),
            }

            # Handle backward compatibility with older 8-field blocks if needed
            recomputed = AuditRecord.compute_hash(payload, prev_hash)
            if recomputed != cur_hash:
                # Try legacy payload shape if older block
                legacy_payload = {
                    "sequence": rec.get("sequence"),
                    "event_id": rec.get("event_id"),
                    "timestamp": rec.get("timestamp"),
                    "transaction_ref": rec.get("transaction_ref"),
                    "investigator": rec.get("investigator"),
                    "model_metadata": rec.get("model_metadata"),
                    "structured_evidence": rec.get("structured_evidence"),
                    "report_summary": rec.get("report_summary"),
                }
                legacy_recomputed = AuditRecord.compute_hash(legacy_payload, prev_hash)
                if legacy_recomputed == cur_hash:
                    recomputed = legacy_recomputed

            if recomputed != cur_hash:
                return {
                    "is_valid": False,
                    "total_records": len(records),
                    "broken_at_index": idx,
                    "event_id": rec.get("event_id"),
                    "transaction_id": rec.get("transaction_id", rec.get("transaction_ref")),
                    "status": "CONTENT_TAMPERED",
                    "message": f"Unauthorized payload alteration detected in block {idx} ('{rec.get('event_id')}').",
                    "stored_hash": cur_hash,
                    "recomputed_hash": recomputed
                }

            expected_prev = cur_hash

        return {
            "is_valid": True,
            "total_records": len(records),
            "status": "VERIFIED_SECURE",
            "chain_head_hash": expected_prev,
            "message": f"All {len(records)} blocks verified successfully. SHA-256 chain is immutable and intact."
        }

    def simulate_tampering(
        self,
        record_index: int = 0,
        field_to_alter: str = "report_summary",
        fake_value: str = "UNAUTHORIZED_ALTERATION_ATTEMPT"
    ) -> Dict[str, Any]:
        """
        Creates an in-memory deep copy of the chain and mutates a field.
        The persistent storage ledger on disk is NEVER touched.
        """
        records = self.get_all_records()
        if not records:
            return {"error": "Chain is empty; please record at least one investigation before simulating tampering."}

        target_idx = max(0, min(record_index, len(records) - 1))
        
        # Safe in-memory clone
        cloned_records = copy.deepcopy(records)
        target_block = cloned_records[target_idx]
        original_val = target_block.get(field_to_alter)

        # Apply simulated unauthorized modification
        target_block[field_to_alter] = fake_value

        # Run verification against the tampered clone
        verification_result = self.verify_chain(cloned_records)

        # Verify real chain remains completely untampered
        real_chain_verification = self.verify_chain()

        return {
            "simulation_successful": True,
            "target_block_index": target_idx,
            "tampered_field": field_to_alter,
            "original_value": str(original_val)[:100],
            "tampered_value": str(fake_value)[:100],
            "tampered_chain_verification": verification_result,
            "real_ledger_is_intact": real_chain_verification.get("is_valid", False),
            "real_ledger_total_records": real_chain_verification.get("total_records", 0)
        }
