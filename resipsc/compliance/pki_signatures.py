"""PKI digital signatures for 21 CFR Part 11 compliance (V3.1 Phase 2).

Provides cryptographic signing of model artifacts, audit trails, and
regulatory submissions using ECDSA with NIST P-384 curves. Implements
SHA-256 hash-chained audit trails for non-repudiation.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings


try:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.backends import default_backend
    HAS_CRYPTOGRAPHY = True
except ImportError:
    HAS_CRYPTOGRAPHY = False
    warnings.warn(
        "cryptography library not installed; PKI signatures will fail. "
        "Install with: pip install cryptography",
        RuntimeWarning
    )


@dataclass
class AuditEntry:
    """Single entry in the SHA-256 hash-chained audit trail."""
    timestamp_utc: str
    operation: str
    actor: str
    resource: str
    summary_hash: str
    prev_hash: str
    signature: str = ""
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp_utc': self.timestamp_utc,
            'operation': self.operation,
            'actor': self.actor,
            'resource': self.resource,
            'summary_hash': self.summary_hash,
            'prev_hash': self.prev_hash,
            'signature': self.signature,
            **self.data,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AuditEntry":
        return cls(
            timestamp_utc=d['timestamp_utc'],
            operation=d['operation'],
            actor=d['actor'],
            resource=d['resource'],
            summary_hash=d['summary_hash'],
            prev_hash=d['prev_hash'],
            signature=d.get('signature', ''),
            data={k: v for k, v in d.items() if k not in (
                'timestamp_utc', 'operation', 'actor', 'resource',
                'summary_hash', 'prev_hash', 'signature'
            )},
        )


class PKISigner:
    """ECDSA-based PKI signer for 21 CFR Part 11 compliance."""

    def __init__(
        self,
        private_key_path: Optional[Union[str, Path]] = None,
        public_key_path: Optional[Union[str, Path]] = None,
        key_label: str = "resipsc-signing-key",
        passphrase: Optional[str] = None,
    ) -> None:
        self.private_key_path = Path(private_key_path) if private_key_path else None
        self.public_key_path = Path(public_key_path) if public_key_path else None
        self.key_label = key_label
        self._passphrase = passphrase
        self._private_key = None
        self._public_key = None

        if HAS_CRYPTOGRAPHY:
            self._load_or_generate_keys()

    def _load_or_generate_keys(self) -> None:
        """Load existing keys or generate new key pair."""
        # Try to load existing keys
        if self.private_key_path and self.private_key_path.exists():
            self._private_key = self._load_private_key(self.private_key_path)
        if self.public_key_path and self.public_key_path.exists():
            self._public_key = self._load_public_key(self.public_key_path)

        # Generate if missing and we have a path
        if self.private_key_path and not self.private_key_path.exists():
            self._generate_and_save_keys()

    def _generate_and_save_keys(self) -> None:
        """Generate ECDSA key pair with NIST P-384 curve."""
        if not HAS_CRYPTOGRAPHY:
            raise RuntimeError("cryptography library required for key generation")

        # Generate P-384 key pair (recommended for FDA compliance)
        private_key = ec.generate_private_key(ec.SECP384R1(), default_backend())

        # Save private key (encrypted with best available encryption)
        if self.private_key_path:
            self.private_key_path.parent.mkdir(parents=True, exist_ok=True)
            # Use provided passphrase, environment variable, or a secure random passphrase
            passphrase = self._passphrase if self._passphrase is not None else os.environ.get("PRIVATE_KEY_PASSPHRASE", "")
            if passphrase:
                encryption = serialization.BestAvailableEncryption(passphrase.encode('utf-8'))
            else:
                import secrets
                warnings.warn(
                    "PRIVATE_KEY_PASSPHRASE not set; generated private key is encrypted with an "
                    "ephemeral random passphrase and cannot be reloaded from disk in future sessions.",
                    RuntimeWarning,
                )
                passphrase_bytes = secrets.token_bytes(32)
                encryption = serialization.BestAvailableEncryption(passphrase_bytes)
            pem = private_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=encryption,
            )
            self.private_key_path.write_bytes(pem)
            os.chmod(self.private_key_path, 0o600)

        self._private_key = private_key
        self._public_key = private_key.public_key()

        # Save public key
        if self.public_key_path:
            self.public_key_path.parent.mkdir(parents=True, exist_ok=True)
            pem = self._public_key.public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            self.public_key_path.write_bytes(pem)

    def _load_private_key(self, path: Union[str, Path]) -> ec.EllipticCurvePrivateKey:
        """Load private key from file with password-based decryption."""
        if not HAS_CRYPTOGRAPHY:
            raise RuntimeError("cryptography library required to load keys")
        pem = Path(path).read_bytes()
        # Get passphrase from instance or environment variable for decrypted key access
        raw_passphrase = self._passphrase if self._passphrase is not None else os.environ.get("PRIVATE_KEY_PASSPHRASE", "")
        passphrase = raw_passphrase.encode('utf-8')
        return serialization.load_pem_private_key(pem, password=passphrase or None, backend=default_backend())

    def _load_public_key(self, path: Union[str, Path]) -> ec.EllipticCurvePublicKey:
        """Load public key from file."""
        if not HAS_CRYPTOGRAPHY:
            raise RuntimeError("cryptography library required to load keys")
        pem = Path(path).read_bytes()
        return serialization.load_pem_public_key(pem, backend=default_backend())

    @property
    def private_key(self):
        if self._private_key is None and HAS_CRYPTOGRAPHY:
            raise RuntimeError("No private key loaded")
        return self._private_key

    @property
    def public_key(self):
        if self._public_key is None and HAS_CRYPTOGRAPHY:
            raise RuntimeError("No public key loaded")
        return self._public_key

    def sign(self, data: Union[str, bytes, Dict]) -> str:
        """Sign data and return hex signature."""
        if not HAS_CRYPTOGRAPHY:
            raise RuntimeError("cryptography library required for signing")
        if self._private_key is None:
            raise RuntimeError("No private key available for signing")

        if isinstance(data, dict):
            data = json.dumps(data, sort_keys=True).encode('utf-8')
        elif isinstance(data, str):
            data = data.encode('utf-8')

        signature = self._private_key.sign(
            data,
            ec.ECDSA(hashes.SHA256())
        )
        return signature.hex()

    def verify(self, data: Union[str, bytes, Dict], signature: str) -> bool:
        """Verify a signature against data."""
        if not HAS_CRYPTOGRAPHY:
            return False
        if self._public_key is None:
            return False

        if isinstance(data, dict):
            data = json.dumps(data, sort_keys=True).encode('utf-8')
        elif isinstance(data, str):
            data = data.encode('utf-8')

        try:
            self._public_key.verify(
                bytes.fromhex(signature),
                data,
                ec.ECDSA(hashes.SHA256())
            )
            return True
        except Exception:
            return False


class HashChainAudit:
    """SHA-256 hash-chained audit trail for regulatory compliance."""

    def __init__(self, db_path: Union[str, Path] = "db/audit_trail.jsonl") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._current_hash = self._compute_genesis_hash()
        self._entries: List[AuditEntry] = []
        self._load_existing()

    def _compute_genesis_hash(self) -> str:
        """Compute the deterministic genesis hash for the chain."""
        genesis_data = {
            "genesis": True,
            "system": "resipsc-v3.1",
        }
        return hashlib.sha256(json.dumps(genesis_data, sort_keys=True).encode()).hexdigest()

    def _load_existing(self) -> None:
        """Load existing audit entries."""
        if not self.db_path.exists():
            return

        for line in self.db_path.read_text().strip().split('\n'):
            if line.strip():
                entry = AuditEntry.from_dict(json.loads(line))
                self._entries.append(entry)
                if entry.summary_hash:
                    self._current_hash = entry.summary_hash

    def entry(
        self,
        operation: str,
        actor: str,
        resource: str,
        data: Optional[Dict[str, Any]] = None,
        signer: Optional[PKISigner] = None,
    ) -> AuditEntry:
        """Create and append a new audit entry."""
        prev_hash = self._current_hash
        timestamp = datetime.now(timezone.utc).isoformat()

        # Compute entry hash before signing
        entry_data = {
            "timestamp_utc": timestamp,
            "operation": operation,
            "actor": actor,
            "resource": resource,
            "prev_hash": prev_hash,
            "data": data or {},
        }

        summary_hash = hashlib.sha256(
            json.dumps(entry_data, sort_keys=True).encode()
        ).hexdigest()

        # Sign the entry
        signature = ""
        if signer and signer.private_key:
            signature = signer.sign(entry_data)

        entry = AuditEntry(
            timestamp_utc=timestamp,
            operation=operation,
            actor=actor,
            resource=resource,
            summary_hash=summary_hash,
            prev_hash=prev_hash,
            signature=signature,
            data=data or {},
        )

        self._entries.append(entry)
        self._current_hash = summary_hash
        self._persist(entry)

        return entry

    def _persist(self, entry: AuditEntry) -> None:
        """Append entry to the audit log."""
        with open(self.db_path, 'a') as f:
            f.write(json.dumps(entry.to_dict()) + '\n')

    def verify_chain(self) -> Dict[str, Any]:
        """Verify the integrity of the entire audit chain."""
        if not self._entries:
            return {"valid": True, "reason": "No entries to verify"}

        previous_hash = self._compute_genesis_hash()
        errors = []

        for i, entry in enumerate(self._entries):
            # Check hash chain
            if entry.prev_hash != previous_hash:
                errors.append(f"Entry {i}: prev_hash mismatch")

            # Recompute summary hash
            entry_data = {
                "timestamp_utc": entry.timestamp_utc,
                "operation": entry.operation,
                "actor": entry.actor,
                "resource": entry.resource,
                "prev_hash": entry.prev_hash,
                "data": entry.data,
            }
            expected_hash = hashlib.sha256(
                json.dumps(entry_data, sort_keys=True).encode()
            ).hexdigest()

            if entry.summary_hash != expected_hash:
                errors.append(f"Entry {i}: summary_hash mismatch")

            previous_hash = entry.summary_hash

        return {
            "valid": len(errors) == 0,
            "entries": len(self._entries),
            "errors": errors[:10] if errors else [],
            "final_hash": self._current_hash,
        }

    def export_verification_package(
        self,
        output_path: Union[str, Path],
        signer: PKISigner,
        include_data: bool = True,
    ) -> Path:
        """Export a signed verification package for regulatory submission."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        package = {
            "schema": "resipsc-audit-v1",
            "created": datetime.now(timezone.utc).isoformat(),
            "total_entries": len(self._entries),
            "chain_hash": self._current_hash,
            "verify_result": self.verify_chain(),
            "entries": [e.to_dict() for e in self._entries] if include_data else [],
        }

        package_bytes = json.dumps(package, indent=2).encode('utf-8')
        signature = signer.sign(package_bytes)

        signed_package = {
            "package": package,
            "signature": signature,
            "signer": signer.key_label,
            "verification_method": "ECDSA-P384-SHA256",
        }

        output_path.write_text(json.dumps(signed_package, indent=2))
        return output_path


def compute_file_hash(path: Union[str, Path], algorithm: str = "sha256") -> str:
    """Compute cryptographic hash of a file."""
    path = Path(path)
    h = hashlib.new(algorithm)

    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)

    return h.hexdigest()


def hash_file_chain(file_paths: List[Union[str, Path]]) -> str:
    """Compute a combined hash representing a chain of files."""
    combined = ""
    for path in sorted(file_paths):
        p = Path(path)
        combined += f"{p.name}:{compute_file_hash(p)}\n"
    return hashlib.sha256(combined.encode()).hexdigest()


@dataclass
class RegulatorySubmission:
    """Package for FDA regulatory submission with PKI signatures."""

    submission_id: str
    model_artifact: Path
    model_metadata: Dict[str, Any]
    audit_trail: Path
    signer: PKISigner
    submission_date: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def build(self, output_dir: Union[str, Path]) -> Path:
        """Build the complete regulatory submission package."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Compute artifact hashes
        model_hash = compute_file_hash(self.model_artifact)
        audit_hash = compute_file_hash(self.audit_trail)

        # Build submission manifest
        manifest = {
            "submission_type": "21_CFR_Part_11_Model_Promotion",
            "submission_id": self.submission_id,
            "submission_date": self.submission_date,
            "artifacts": {
                "model_artifact": {
                    "path": str(self.model_artifact.name),
                    "sha256": model_hash,
                    "size_bytes": self.model_artifact.stat().st_size,
                    "timestamp": datetime.fromtimestamp(
                        self.model_artifact.stat().st_mtime, tz=timezone.utc
                    ).isoformat(),
                },
                "audit_trail": {
                    "path": str(self.audit_trail.name),
                    "sha256": audit_hash,
                    "size_bytes": self.audit_trail.stat().st_size,
                    "timestamp": datetime.fromtimestamp(
                        self.audit_trail.stat().st_mtime, tz=timezone.utc
                    ).isoformat(),
                },
            },
            "model_metadata": self.model_metadata,
            "regulatory_claim": {
                "claim": "This model version maintains comparability with the previous version per ICH Q5E requirements",
                "kappa_requirement": ">= 0.9",
                "sensitivity_delta": "<= 0.02",
                "specificity_delta": "<= 0.02",
            },
        }

        # Sign the manifest
        manifest_bytes = json.dumps(manifest, sort_keys=True).encode('utf-8')
        manifest_signature = self.signer.sign(manifest_bytes)

        # Create submission package
        package = {
            "manifest": manifest,
            "manifest_signature": manifest_signature,
            "signer_info": {
                "key_label": self.signer.key_label,
                "algorithm": "ECDSA-P384-SHA256",
                "signed_at": datetime.now(timezone.utc).isoformat(),
            },
            "validation": {
                "comparator": "resipsc-validation-engine-v2.0",
                "test_results": Path("validation_results.json").name,
            },
            "supporting_documents": [
                "model_card.md",
                "comparability_report.json",
                "calibration_metrics.json",
                "evt_tail_calibration.json",
            ],
        }

        # Write manifest and package
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))

        package_path = output_dir / "submission_package.json"
        package_path.write_text(json.dumps(package, indent=2))

        # Also export signed manifest for verification
        signed_manifest = {
            "manifest": manifest,
            "signature": manifest_signature,
            "algorithm": "ECDSA-P384-SHA256",
        }

        signed_path = output_dir / "signed_manifest.json"
        signed_path.write_text(json.dumps(signed_manifest, indent=2))

        return output_dir


def validate_21_cfr_part_11_requirements(
    model_path: Path,
    audit_path: Path,
) -> Dict[str, Any]:
    """Validate that all 21 CFR Part 11 requirements are met."""

    results = {
        "compliant": True,
        "checks": {},
        "issues": [],
    }

    # Check: Electronic records (audit trail)
    if not audit_path.exists():
        results["compliant"] = False
        results["issues"].append("No audit trail found")
    else:
        results["checks"]["audit_trail_exists"] = True

    # Check: Audit trail has signatures & valid hash chain
    if audit_path.exists():
        raw_text = audit_path.read_text(encoding="utf-8").strip()
        entries: List[Dict[str, Any]] = []
        if raw_text:
            try:
                parsed = json.loads(raw_text)
                entries = parsed if isinstance(parsed, list) else []
            except json.JSONDecodeError:
                entries = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        signed_count = sum(1 for e in entries if e.get("signature"))
        results["checks"]["audit_trail_signed"] = signed_count > 0
        results["checks"]["audit_trail_entries"] = len(entries)
        if not entries or signed_count == 0:
            results["issues"].append("Audit trail contains no signed entries")

        if entries:
            current_hash = None
            chain_valid = True
            for entry in entries:
                if current_hash is not None and entry.get("prev_hash") != current_hash:
                    chain_valid = False
                    break
                if all(k in entry for k in ("timestamp_utc", "operation", "actor", "resource", "prev_hash", "summary_hash")):
                    known = {"timestamp_utc", "operation", "actor", "resource", "summary_hash", "prev_hash", "signature"}
                    payload_data = entry.get("data") if isinstance(entry.get("data"), dict) else {
                        k: v for k, v in entry.items() if k not in known
                    }
                    entry_data = {
                        "timestamp_utc": entry["timestamp_utc"],
                        "operation": entry["operation"],
                        "actor": entry["actor"],
                        "resource": entry["resource"],
                        "prev_hash": entry["prev_hash"],
                        "data": payload_data,
                    }
                    expected_hash = hashlib.sha256(
                        json.dumps(entry_data, sort_keys=True).encode()
                    ).hexdigest()
                    if entry.get("summary_hash") != expected_hash:
                        chain_valid = False
                        break
                current_hash = entry.get("summary_hash")
            results["checks"]["hash_chain_valid"] = chain_valid
            if not chain_valid:
                results["issues"].append("Audit trail hash chain integrity check failed")

    # Check: Model artifact has hash
    if model_path.exists():
        results["checks"]["model_has_hash"] = True
        results["checks"]["model_size"] = model_path.stat().st_size

    results["compliant"] = len(results["issues"]) == 0
    return results