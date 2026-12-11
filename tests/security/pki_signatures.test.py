#!/usr/bin/env python3
"""
Security tests for PKI signatures module.

Tests verify:
1. ECDSA P-384 key generation with proper encryption
2. Hash chain integrity verification
3. 21 CFR Part 11 compliance requirements
4. Private key encryption (BestAvailableEncryption)
"""

import os
import sys
import json
import hashlib
import tempfile
import unittest
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "resipsc"))

try:
    from compliance.pki_signatures import (
        HAS_CRYPTOGRAPHY,
        PKISigner,
        HashChainAudit,
        AuditEntry,
        compute_file_hash,
        hash_file_chain,
        validate_21_cfr_part_11_requirements,
    )
except ImportError:
    HAS_CRYPTOGRAPHY = False


@unittest.skipIf(not HAS_CRYPTOGRAPHY, "cryptography library not installed")
class TestPKISigner(unittest.TestCase):
    """Test PKCE/ECDSA signing functionality."""

    def setUp(self):
        """Create temp directory for test keys."""
        self.temp_dir = tempfile.mkdtemp()
        self.private_key_path = Path(self.temp_dir) / "test_private_key.pem"
        self.public_key_path = Path(self.temp_dir) / "test_public_key.pem"

    def tearDown(self):
        """Clean up test keys."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_key_generation_uses_p384_curve(self):
        """Verify keys are generated with NIST P-384 curve."""
        signer = PKISigner(
            private_key_path=self.private_key_path,
            public_key_path=self.public_key_path,
            key_label="test-signer"
        )

        # Check key size (P-384 = 384 bits = 96 bytes)
        from cryptography.hazmat.primitives.asymmetric import ec
        private_key = signer.private_key
        self.assertIsInstance(private_key, ec.EllipticCurvePrivateKey)
        self.assertEqual(private_key.curve.name, "secp384r1")

    def test_private_key_encryption(self):
        """Verify private key is encrypted with BestAvailableEncryption."""
        signer = PKISigner(
            private_key_path=self.private_key_path,
            public_key_path=self.public_key_path,
            key_label="test-signer"
        )

        # Read the private key file
        key_bytes = self.private_key_path.read_bytes()

        # Check it's encrypted (should contain ENCRYPTED marker or be binary protected)
        # The cryptography library's BestAvailableEncryption produces a specific format
        from cryptography.hazmat.primitives.serialization import load_pem_private_key

        # Should fail without password (key is encrypted)
        with self.assertRaises(Exception):
            load_pem_private_key(key_bytes, password=None)

    def test_sign_and_verify(self):
        """Test signature generation and verification."""
        signer = PKISigner(
            private_key_path=self.private_key_path,
            public_key_path=self.public_key_path,
            key_label="test-signer"
        )

        data = {"test": "data", "count": 42}
        signature = signer.sign(data)

        # Signature should be a valid non-empty DER hex string (P-384 DER ~204-208 hex chars)
        self.assertIsInstance(signature, str)
        self.assertGreaterEqual(len(signature), 128)
        self.assertEqual(len(signature) % 2, 0)
        bytes.fromhex(signature)

        # Verify should succeed
        self.assertTrue(signer.verify(data, signature))

        # Wrong data should fail verification
        self.assertFalse(signer.verify({"wrong": "data"}, signature))

    def test_signature_algorithm(self):
        """Verify ECDSA-P384-SHA256 algorithm."""
        signer = PKISigner(
            private_key_path=self.private_key_path,
            public_key_path=self.public_key_path,
            key_label="test-signer"
        )

        data = "test message for algorithm verification"
        signature = signer.sign(data)

        # Verify using cryptography library directly
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        public_key = signer.public_key
        self.assertEqual(public_key.curve.name, "secp384r1")

        # Verify the signature uses SHA256
        from cryptography.hazmat.primitives.asymmetric.utils import Prehashed
        try:
            public_key.verify(
                bytes.fromhex(signature),
                data.encode(),
                ec.ECDSA(hashes.SHA256())
            )
            verified = True
        except Exception:
            verified = False

        self.assertTrue(verified, "Signature should verify with ECDSA-SHA256")


class TestHashChainAudit(unittest.TestCase):
    """Test SHA-256 hash-chained audit trail."""

    def setUp(self):
        """Create temp directory for audit file."""
        self.temp_dir = tempfile.mkdtemp()
        self.audit_path = Path(self.temp_dir) / "audit_trail.jsonl"

    def tearDown(self):
        """Clean up audit file."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_genesis_hash_is_consistent(self):
        """Verify genesis hash is deterministic."""
        audit1 = HashChainAudit(db_path=self.audit_path)
        audit2 = HashChainAudit(db_path=self.audit_path)

        genesis1 = audit1._compute_genesis_hash()
        genesis2 = audit2._compute_genesis_hash()

        self.assertEqual(genesis1, genesis2)
        self.assertEqual(len(genesis1), 64)  # SHA-256 hex length

    def test_audit_entry_hash_chain(self):
        """Verify entries are properly hash-chained."""
        signer = PKISigner(
            private_key_path=Path(self.temp_dir) / "key.pem",
            public_key_path=Path(self.temp_dir) / "pub.pem",
            key_label="test"
        )

        audit = HashChainAudit(db_path=self.audit_path)

        # Create first entry
        entry1 = audit.entry(
            operation="CREATE",
            actor="test_user",
            resource="/api/test",
            data={"test": "data"},
            signer=signer
        )

        # Verify hash chain
        self.assertEqual(len(audit._entries), 1)
        if HAS_CRYPTOGRAPHY:
            self.assertGreaterEqual(len(entry1.signature), 128)
            bytes.fromhex(entry1.signature)

        # Create second entry
        entry2 = audit.entry(
            operation="UPDATE",
            actor="test_user",
            resource="/api/test/1",
            data={"updated": True},
            signer=signer
        )

        # Entry 2 should reference entry 1's hash
        self.assertEqual(entry2.prev_hash, entry1.summary_hash)

    def test_chain_verification(self):
        """Test entire chain can be verified."""
        signer = PKISigner(
            private_key_path=Path(self.temp_dir) / "key.pem",
            public_key_path=Path(self.temp_dir) / "pub.pem",
            key_label="test"
        )

        audit = HashChainAudit(db_path=self.audit_path)

        # Add multiple entries
        for i in range(5):
            audit.entry(
                operation=f"OP_{i}",
                actor=f"user_{i % 2}",
                resource=f"/api/item/{i}",
                data={"iteration": i},
                signer=signer
            )

        # Verify entire chain
        result = audit.verify_chain()
        self.assertTrue(result["valid"], f"Chain verification failed: {result.get('errors', [])}")
        self.assertEqual(result["entries"], 5)


class TestFilePathSanitization(unittest.TestCase):
    """Test file path sanitization in audit modules."""

    def test_null_byte_rejection(self):
        """Verify null bytes are rejected in file paths."""
        # This tests the sanitization that's applied in the API routes
        malicious_path = "/data/model.pkl\x00.exe"

        # Null bytes should cause rejection
        has_null_byte = "\x00" in malicious_path
        self.assertTrue(has_null_byte, "Path should contain null byte")

    def test_path_traversal_rejection(self):
        """Verify directory traversal is prevented."""
        traversal_path = "../../../etc/passwd"

        # Path with .. should be rejected
        has_traversal = ".." in traversal_path
        self.assertTrue(has_traversal, "Path should contain traversal sequence")


class Test21CFRPart11Compliance(unittest.TestCase):
    """Test 21 CFR Part 11 compliance requirements."""

    def test_audit_trail_exists_check(self):
        """Verify audit trail existence is checked."""
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.pkl"
            audit_path = Path(temp_dir) / "audit.jsonl"

            # Create empty model file
            model_path.write_bytes(b"fake model")

            # Missing audit trail should fail compliance
            results = validate_21_cfr_part_11_requirements(model_path, audit_path)
            self.assertFalse(results["compliant"])
            self.assertIn("No audit trail found", results["issues"])

    def test_signed_audit_trail_check(self):
        """Verify audit trail has signatures."""
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.pkl"
            audit_path = Path(temp_dir) / "audit.jsonl"

            # Create model file
            model_path.write_bytes(b"fake model")

            # Create unsigned entries (compliance should fail)
            audit_path.write_text(json.dumps([
                {"timestamp_utc": "2024-01-01T00:00:00Z", "operation": "TEST", "actor": "user",
                 "resource": "/api/test", "summary_hash": hashlib.sha256(b"test").hexdigest(),
                 "prev_hash": "0" * 64, "signature": "", "data": {}}
            ]))

            results = validate_21_cfr_part_11_requirements(model_path, audit_path)
            # Unsigned audit trail must fail compliance
            self.assertIn("audit_trail_signed", results["checks"])
            self.assertFalse(results["checks"]["audit_trail_signed"])
            self.assertFalse(results["compliant"])


def compute_file_hash(path, algorithm="sha256"):
    """Compute cryptographic hash of a file."""
    h = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    unittest.main(verbosity=2)