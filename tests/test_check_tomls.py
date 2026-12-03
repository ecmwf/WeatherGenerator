import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECKER = Path(__file__).resolve().parents[1] / "scripts" / "check_tomls.py"
METADATA = """\
[project]
requires-python = ">=3.12,<3.13"

[build-system]
requires = ["hatchling"]
"""


class TestTomlChecker(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.script = root / "scripts" / CHECKER.name
        self.script.parent.mkdir()
        shutil.copyfile(CHECKER, self.script)
        self.main = root / "pyproject.toml"
        self.main.write_text(METADATA)
        for package in ("evaluate", "common", "metrics", "readers_extra"):
            path = root / "packages" / package / "pyproject.toml"
            path.parent.mkdir(parents=True)
            path.write_text(METADATA)
        self.common = root / "packages" / "common" / "pyproject.toml"

    def run_checker(self, *flags):
        return subprocess.run(
            [sys.executable, *flags, self.script], capture_output=True, text=True, check=False
        )

    def test_matching_metadata(self):
        result = self.run_checker()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_mismatched_values(self):
        for field, old, new in (
            ("project.requires-python", ">=3.12,<3.13", ">=3.11"),
            ("build-system", "hatchling", "setuptools"),
        ):
            self.common.write_text(METADATA.replace(old, new))
            for flags in ([], ["-O"]):
                with self.subTest(field=field, flags=flags):
                    result = self.run_checker(*flags)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(field, result.stderr)
                    self.assertIn(str(self.common), result.stderr)

    def test_missing_field(self):
        for path in (self.common, self.main):
            with self.subTest(path=path):
                path.write_text(METADATA.replace('requires-python = ">=3.12,<3.13"', ""))
                result = self.run_checker("-O")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("project.requires-python", result.stderr)
                self.assertIn(str(path), result.stderr)
                path.write_text(METADATA)
