#!/usr/bin/env python3
"""Offline error-boundary tests for public decTest acquisition."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error


SCRIPT = Path(__file__).with_name("fetch_dectest.py")


class FetchDecTest(unittest.TestCase):
    def invoke(self, destination, optional=False):
        args = [str(SCRIPT), str(destination)]
        if optional:
            args.append("--optional")
        output = io.StringIO()
        with patch.object(sys, "argv", args), redirect_stderr(output), redirect_stdout(output):
            with self.assertRaises(SystemExit) as result:
                runpy.run_path(str(SCRIPT), run_name="__main__")
        return result.exception.code, output.getvalue()

    def test_network_unavailable(self):
        for error in (urllib.error.URLError("offline"), TimeoutError("offline"), OSError("offline")):
            for optional in (False, True):
                with self.subTest(error=type(error).__name__, optional=optional):
                    with tempfile.TemporaryDirectory() as directory:
                        destination = Path(directory) / "download/dectest.zip"
                        with patch("urllib.request.urlopen", side_effect=error):
                            code, output = self.invoke(destination, optional)
                        self.assertEqual(code, 0 if optional else 1)
                        self.assertIn("::warning::" if optional else "::error::", output)
                        self.assertIn("dependency unavailable", output)
                        self.assertFalse(destination.parent.exists())

    def test_integrity_failure(self):
        for optional in (False, True):
            with self.subTest(optional=optional), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "download/dectest.zip"
                with patch("urllib.request.urlopen", return_value=io.BytesIO(b"not the pinned archive")):
                    code, output = self.invoke(destination, optional)
                self.assertEqual(code, 1)
                self.assertIn("::error::decTest archive does not match the pinned SHA-256", output)
                self.assertFalse(destination.parent.exists())

    def test_existing_destination(self):
        for optional in (False, True):
            with self.subTest(optional=optional), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "dectest.zip"
                destination.write_bytes(b"existing input")
                with patch("urllib.request.urlopen") as download:
                    code, output = self.invoke(destination, optional)
                self.assertEqual(code, 2)
                self.assertIn("destination must not already exist", output)
                self.assertEqual(destination.read_bytes(), b"existing input")
                download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
