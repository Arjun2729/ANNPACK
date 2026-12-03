"""Adversarial tests for the pilot preflight, without a Rust binary."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location(
    "verify_knowledge_lock", Path(__file__).parents[1] / "scripts/verify_knowledge_lock.py"
)
lock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lock)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "lock.json"
        (self.root / "pack").write_bytes(b"artifact bytes")
        self.item = {
            "name": "support", "path": "pack",
            "sha256": hashlib.sha256(b"artifact bytes").hexdigest(),
            "root": "a" * 64, "trust_root": "trust.json",
            "channel_state": "channel.json", "retained_state": "retained.json",
            "publisher": "example.com", "corpus": "support", "channel": "production",
        }
        (self.root / "retained.json").write_text(json.dumps({
            "publisher": "example.com", "corpus": "support", "channel": "production",
            "highest_sequence": 4, "statement_digest": "b" * 64
        }))
        self.write_lock()

    def write_lock(self):
        self.path.write_text(json.dumps({"schema": "annpack-pilot-lock-v1",
                                        "packs": [self.item]}))

    @patch.object(lock.subprocess, "run")
    def test_valid_report_accepted(self, run):
        run.return_value = SimpleNamespace(stdout=json.dumps({
            "integrity_verified": True, "root_hash": "a" * 64,
            "policy": {"permitted": True}
        }))
        self.assertTrue(lock.verify_lock(self.path, "annpack")["all_verified"])
        self.assertIn("--retained-state", run.call_args.args[0])

    @patch.object(lock.subprocess, "run")
    def test_missing_retained_state_cannot_downgrade_to_first_contact(self, run):
        (self.root / "retained.json").unlink()
        with self.assertRaises(FileNotFoundError):
            lock.verify_lock(self.path, "annpack")
        run.assert_not_called()

    @patch.object(lock.subprocess, "run")
    def test_changed_bytes_refused_before_verifier(self, run):
        (self.root / "pack").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            lock.verify_lock(self.path, "annpack")
        run.assert_not_called()

    @patch.object(lock.subprocess, "run")
    def test_valid_signature_wrong_root_is_not_accepted(self, run):
        run.return_value = SimpleNamespace(stdout=json.dumps({
            "integrity_verified": True, "root_hash": "c" * 64,
            "policy": {"permitted": True}
        }))
        with self.assertRaises(ValueError):
            lock.verify_lock(self.path, "annpack")

    @patch.object(lock.subprocess, "run")
    def test_denied_policy_is_not_accepted(self, run):
        run.return_value = SimpleNamespace(stdout=json.dumps({
            "integrity_verified": True, "root_hash": "a" * 64,
            "policy": {"permitted": False}
        }))
        with self.assertRaises(ValueError):
            lock.verify_lock(self.path, "annpack")


if __name__ == "__main__":
    unittest.main()
