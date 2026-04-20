"""Unit tests for coding agent components."""

import tempfile
import os
from pathlib import Path

import pytest

from packages.coding.schemas import (
    RepoContext,
    FileContent,
    Patch,
    PatchResult,
    TestResult,
    TestFailure,
    Diagnostics,
    DiagnosticError,
    FailureType,
    Task,
    RepairResult,
)
from packages.coding.repo_nav.navigator import RepoNavigator
from packages.coding.patcher.patcher import Patcher
from packages.coding.diagnostics.parser import DiagnosticsParser


class TestRepoNavigator:
    """Tests for repository scanning and navigation."""

    def _make_sample_repo(self, tmpdir: str) -> str:
        """Create a minimal sample Python repo for testing."""
        repo = Path(tmpdir) / "sample_repo"
        repo.mkdir()

        # Create files
        (repo / "main.py").write_text("def hello():\n    return 'hello'\n")
        (repo / "utils.py").write_text("def add(a, b):\n    return a + b\n")
        (repo / "requirements.txt").write_text("pytest>=7.0\nrequests>=2.28\n")

        tests_dir = repo / "tests"
        tests_dir.mkdir()
        (tests_dir / "test_main.py").write_text("from main import hello\n\ndef test_hello():\n    assert hello() == 'hello'\n")

        return str(repo)

    def test_scan_basic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = self._make_sample_repo(tmpdir)
            nav = RepoNavigator()
            ctx = nav.scan(repo_path)

            assert ctx.root_path == repo_path
            assert ctx.language == "python"
            assert len(ctx.file_tree) >= 3
            assert any("main.py" in f for f in ctx.file_tree)
            assert any("utils.py" in f for f in ctx.file_tree)

    def test_get_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = self._make_sample_repo(tmpdir)
            nav = RepoNavigator()
            ctx = nav.scan(repo_path)

            file = nav.get_file(ctx, "main.py")
            assert file is not None
            assert "hello" in file.content
            assert file.language == "python"
            assert file.line_count == 2

    def test_get_file_nonexistent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = self._make_sample_repo(tmpdir)
            nav = RepoNavigator()
            ctx = nav.scan(repo_path)

            file = nav.get_file(ctx, "nonexistent.py")
            assert file is None

    def test_search(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = self._make_sample_repo(tmpdir)
            nav = RepoNavigator()
            ctx = nav.scan(repo_path)

            results = nav.search(ctx, "hello")
            assert len(results) >= 1
            assert any("hello" in f.content for f in results)

    def test_detect_dependencies(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = self._make_sample_repo(tmpdir)
            nav = RepoNavigator()
            ctx = nav.scan(repo_path)

            assert "pytest" in ctx.dependencies
            assert "requests" in ctx.dependencies

    def test_scan_nonexistent_raises(self):
        nav = RepoNavigator()
        with pytest.raises(ValueError):
            nav.scan("/nonexistent/path")

    def test_extension_filter(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = self._make_sample_repo(tmpdir)
            nav = RepoNavigator()
            ctx = nav.scan(repo_path, extensions=[".py"])

            assert all(f.endswith(".py") for f in ctx.file_tree)

    def test_get_context_for_task(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = self._make_sample_repo(tmpdir)
            nav = RepoNavigator()
            ctx = nav.scan(repo_path)

            task_ctx = nav.get_context_for_task(ctx, target_files=["main.py"])
            assert len(task_ctx.relevant_files) >= 1
            assert any(f.path == "main.py" for f in task_ctx.relevant_files)


class TestPatcher:
    """Tests for patch proposal and application."""

    def test_propose_patch(self):
        patcher = Patcher()
        patch = patcher.propose(
            file_path="src/main.py",
            original="def foo(): pass\n",
            modified="def foo(): return 42\n",
            description="Add return value",
            confidence=0.8,
        )
        assert patch.id.startswith("patch_")
        assert patch.file_path == "src/main.py"
        assert "---" in patch.diff
        assert "+++" in patch.diff
        assert patch.confidence == 0.8

    def test_validate_good_patch(self):
        patcher = Patcher()
        patch = patcher.propose(
            file_path="main.py",
            original="hello\n",
            modified="world\n",
        )
        errors = patcher.validate(patch)
        assert len(errors) == 0

    def test_validate_empty_diff(self):
        patch = Patch(id="p1", file_path="main.py", diff="", description="empty")
        patcher = Patcher()
        errors = patcher.validate(patch)
        assert len(errors) > 0
        assert any("empty" in e.lower() for e in errors)

    def test_apply_and_revert(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            (repo / "main.py").write_text("def foo(): pass\n")

            patcher = Patcher()
            patch = patcher.propose(
                file_path="main.py",
                original="def foo(): pass\n",
                modified="def foo(): return 42\n",
            )

            # Apply
            result = patcher.apply(str(repo), patch)
            assert result.success is True
            assert "return 42" in (repo / "main.py").read_text()

            # Revert
            revert_result = patcher.revert(str(repo), patch)
            assert revert_result.success is True

    def test_apply_nonexistent_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            patcher = Patcher()
            patch = patcher.propose(
                file_path="nonexistent.py",
                original="old",
                modified="new",
            )
            result = patcher.apply(tmpdir, patch)
            assert result.success is False


class TestDiagnosticsParser:
    """Tests for diagnostics parsing and classification."""

    def test_parse_passing_tests(self):
        parser = DiagnosticsParser()
        result = TestResult(success=True, total=5, passed=5, failed=0)
        diag = parser.parse_test_output(result)
        assert diag.summary == "All tests passed"

    def test_parse_failing_tests(self):
        parser = DiagnosticsParser()
        result = TestResult(
            success=False,
            total=3,
            passed=2,
            failed=1,
            failures=[
                TestFailure(
                    test_name="test_add",
                    error_message="AssertionError: expected 5, got 4",
                    file_path="test_math.py",
                )
            ],
        )
        diag = parser.parse_test_output(result)
        assert diag.failure_type == FailureType.failing_test
        assert len(diag.errors) >= 1

    def test_classify_syntax_error(self):
        parser = DiagnosticsParser()
        diag = Diagnostics(
            failure_type=FailureType.failing_test,
            errors=[
                DiagnosticError(
                    message="SyntaxError: invalid syntax",
                    source="test",
                )
            ],
        )
        result = parser.classify_failure(diag)
        assert result == FailureType.syntax_or_compile_failure

    def test_classify_repeated_no_progress(self):
        parser = DiagnosticsParser()
        diag = Diagnostics(failure_type=FailureType.failing_test)
        history = [
            type("Obj", (), {"failure_type": FailureType.failing_test})(),
        ] * 3
        result = parser.classify_failure(diag, attempt_history=history)
        assert result == FailureType.repeated_no_progress

    def test_classify_environment_mismatch(self):
        parser = DiagnosticsParser()
        diag = Diagnostics(
            failure_type=FailureType.failing_test,
            errors=[
                DiagnosticError(
                    message="ModuleNotFoundError: No module named 'foo'",
                    source="test",
                )
            ],
        )
        result = parser.classify_failure(diag)
        assert result == FailureType.environment_mismatch
