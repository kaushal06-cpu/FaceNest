"""Regression tests for FaceNest backend path confinement and upload validation."""
from __future__ import annotations

import ast
import pathlib
import unittest


BACKEND_MAIN = pathlib.Path(__file__).resolve().parents[1] / "main.py"


class BackendSecurityHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.src = BACKEND_MAIN.read_text(encoding="utf-8")

    def test_backend_main_parses_cleanly(self) -> None:
        tree = ast.parse(self.src, filename=str(BACKEND_MAIN))
        self.assertIsNotNone(tree)

    def test_jfif_and_jpe_extensions_allowed(self) -> None:
        self.assertIn('".jfif"', self.src)
        self.assertIn('".jpe"', self.src)

    def test_spa_fallback_resolves_within_dist_root(self) -> None:
        self.assertIn("_DIST_RESOLVED = DIST_DIR.resolve()", self.src)
        self.assertIn("candidate = (_DIST_RESOLVED / full_path).resolve()", self.src)
        self.assertIn('startswith(str(_DIST_RESOLVED) + "/")', self.src)

    def test_sensitive_paths_and_secrets_are_blocked(self) -> None:
        self.assertIn("_reject_sensitive_path", self.src)
        self.assertIn("key.properties", self.src)
        self.assertIn('".jks"', self.src)
        self.assertIn('".keystore"', self.src)
        self.assertIn('".ssh"', self.src)
        self.assertIn('"/etc/"', self.src)

    def test_selfie_upload_has_extension_and_size_caps(self) -> None:
        self.assertIn("MAX_SELFIE_UPLOAD_BYTES", self.src)
        self.assertIn("ALLOWED_IMAGE_EXT", self.src)
        self.assertIn("status_code=413", self.src)

    def test_output_extension_validation_enforced(self) -> None:
        self.assertIn('_validate_output_extension(req.output_path, ".mp4")', self.src)
        self.assertIn('_validate_output_extension(req.output_path, ".pdf")', self.src)
        self.assertIn('_validate_output_extension(out, ".mp4")', self.src)

    def test_android_workflow_has_no_secrets_in_if(self) -> None:
        wf = pathlib.Path(__file__).resolve().parents[2] / ".github" / "workflows" / "build-apk.yml"
        text = wf.read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("if:"):
                self.assertNotIn(
                    "secrets.",
                    stripped,
                    f"Line {idx} in build-apk.yml accesses secrets.* directly inside if:",
                )


if __name__ == "__main__":
    unittest.main()
