"""Integration tests for the coding loop pipeline."""

import tempfile
import os
from pathlib import Path

import pytest

from packages.coding.schemas import Task, RepoContext, FileContent
from packages.coding.repo_nav.navigator import RepoNavigator
from packages.coding.patcher.patcher import Patcher
from packages.coding.tester.runner import TestRunner
from packages.coding.diagnostics.parser import DiagnosticsParser
from packages.coding.repair_loop.loop import RepairLoop


class TestCodingLoopIntegration:
    """Integration tests for the full coding agent loop."""

    def _make_broken_repo(self, tmpdir: str) -> str:
        """Create a repo with a known bug for testing."""
        repo = Path(tmpdir) / "broken_repo"
        repo.mkdir()

        # Main file with a bug (wrong addition)
        (repo / "calc.py").write_text(
            "def add(a, b):\n"
            "    return a - b  # BUG: should be +\n"
            "\n"
            "def multiply(a, b):\n"
            "    return a * b\n"
        )

        # Test file
        tests_dir = repo / "tests"
        tests_dir.mkdir()
        (tests_dir / "test_calc.py").write_text(
            "import sys\n"
            "sys.path.insert(0, '..')\n"
            "from calc import add, multiply\n"
            "\n"
            "def test_add():\n"
            "    assert add(2, 3) == 5\n"
            "\n"
            "def test_multiply():\n"
            "    assert multiply(2, 3) == 6\n"
        )

        # Requirements
        (repo / "requirements.txt").write_text("pytest>=7.0\n")

        # pytest config
        (repo / "pytest.ini").write_text(
            "[pytest]\n"
            "testpaths = tests\n"
        )

        return str(repo)

    def test_full_scan_and_test_cycle(self):
        """Test: scan repo → run tests → parse diagnostics → get failures."""
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = self._make_broken_repo(tmpdir)

            # Step 1: Scan repo
            nav = RepoNavigator()
            ctx = nav.scan(repo_path)
            assert ctx.language == "python"
            assert len(ctx.file_tree) >= 2

            # Step 2: Run tests
            runner = TestRunner()
            result = runner.run_tests(repo_path)
            # The broken add() should cause test failure
            assert result.success is False
            assert result.failed >= 1

            # Step 3: Parse diagnostics
            parser = DiagnosticsParser()
            diag = parser.parse_test_output(result)
            assert len(diag.errors) >= 1

    def test_patch_apply_and_verify(self):
        """Test: create patch → apply → run tests → verify fix."""
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = self._make_broken_repo(tmpdir)

            # Step 1: Read original file
            calc_file = Path(repo_path) / "calc.py"
            original = calc_file.read_text()

            # Step 2: Create fix patch
            fixed = original.replace("return a - b  # BUG: should be +", "return a + b  # Fixed")
            patcher = Patcher()
            patch = patcher.propose(
                file_path="calc.py",
                original=original,
                modified=fixed,
                description="Fix addition bug: change - to +",
                confidence=0.9,
            )

            # Step 3: Apply patch
            apply_result = patcher.apply(repo_path, patch)
            assert apply_result.success is True

            # Step 4: Run tests
            runner = TestRunner()
            test_result = runner.run_tests(repo_path)
            assert test_result.success is True

            # Step 5: Revert
            revert_result = patcher.revert(repo_path, patch)

    def test_repair_loop_with_broken_repo(self):
        """Test the repair loop on a repo with a known bug."""
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = self._make_broken_repo(tmpdir)

            task = Task(
                task_id="test_fix_add",
                description="Fix the add function in calc.py",
                repo_path=repo_path,
                target_files=["calc.py"],
                max_retries=3,
            )

            loop = RepairLoop(max_retries=3)
            result = loop.execute(task)

            # The repair loop won't fix anything (model not connected yet)
            # but should complete without error
            assert result.success is False  # No model to generate patches
            assert result.stopped_reason in ("max_retries", "no_progress")
            assert result.total_attempts > 0
