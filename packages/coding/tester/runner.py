"""Test runner for the coding agent.

Executes tests, linters, and type checkers as subprocess calls
and parses their output into structured results.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from packages.coding.schemas import TestResult, TestFailure, LintResult, LintError
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class TestRunner:
    """Executes tests, linters, and type checkers.

    Runs commands as subprocesses and parses output into structured results.
    Supports pytest, unittest, flake8, ruff, mypy, and custom commands.

    Usage:
        runner = TestRunner()
        result = runner.run_tests("/path/to/repo", test_command="pytest -xvs")
        print(result.passed, result.failed)
    """

    def run_tests(
        self,
        repo_path: str,
        test_command: Optional[str] = None,
        test_filter: Optional[str] = None,
        timeout: int = 120,
    ) -> TestResult:
        """Run the test suite.

        Args:
            repo_path: Root directory of the repository.
            test_command: Override test command. Auto-detected if None.
            test_filter: Optional filter to pass to the test command.
            timeout: Maximum runtime in seconds.

        Returns:
            TestResult with pass/fail counts and failure details.
        """
        cmd = test_command or self._detect_test_command(repo_path)
        if test_filter:
            cmd = f"{cmd} {test_filter}"

        start = time.monotonic()
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                cwd=repo_path,
                timeout=timeout,
            )
            runtime = time.monotonic() - start
        except subprocess.TimeoutExpired:
            return TestResult(
                success=False,
                errors=[f"Test execution timed out after {timeout}s"],
                runtime_seconds=float(timeout),
            )
        except Exception as exc:
            return TestResult(
                success=False,
                errors=[f"Test execution failed: {exc}"],
            )

        output = result.stdout + "\n" + result.stderr
        failures = self._parse_test_failures(output)

        test_result = TestResult(
            success=result.returncode == 0,
            passed=self._count_passed(output, failures),
            failed=len(failures),
            failures=failures,
            errors=[output] if result.returncode != 0 else [],
            runtime_seconds=runtime,
        )
        test_result.total = test_result.passed + test_result.failed

        logger.info(
            "tests_run",
            repo_path=repo_path,
            success=test_result.success,
            passed=test_result.passed,
            failed=test_result.failed,
            runtime_seconds=runtime,
        )
        return test_result

    def run_lint(
        self,
        repo_path: str,
        lint_command: Optional[str] = None,
        timeout: int = 60,
    ) -> LintResult:
        """Run a linter.

        Args:
            repo_path: Root directory of the repository.
            lint_command: Override lint command. Auto-detected if None.
            timeout: Maximum runtime in seconds.

        Returns:
            LintResult with errors and warnings.
        """
        cmd = lint_command or self._detect_lint_command(repo_path)

        try:
            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                cwd=repo_path,
                timeout=timeout,
            )
        except (subprocess.TimeoutExpired, Exception) as exc:
            return LintResult(
                success=False,
                errors=[LintError(file_path="", message=str(exc), source="lint")],
            )

        output = result.stdout + "\n" + result.stderr
        errors, warnings = self._parse_lint_output(output)

        lint_result = LintResult(
            success=result.returncode == 0,
            errors=errors,
            warnings=warnings,
        )

        logger.info(
            "lint_run",
            repo_path=repo_path,
            success=lint_result.success,
            errors=len(errors),
            warnings=len(warnings),
        )
        return lint_result

    def run_typecheck(
        self,
        repo_path: str,
        typecheck_command: Optional[str] = None,
        timeout: int = 120,
    ) -> LintResult:
        """Run a type checker.

        Args:
            repo_path: Root directory of the repository.
            typecheck_command: Override typecheck command. Auto-detected if None.
            timeout: Maximum runtime in seconds.

        Returns:
            LintResult with type errors.
        """
        cmd = typecheck_command or self._detect_typecheck_command(repo_path)

        try:
            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                cwd=repo_path,
                timeout=timeout,
            )
        except (subprocess.TimeoutExpired, Exception) as exc:
            return LintResult(
                success=False,
                errors=[LintError(file_path="", message=str(exc), source="typecheck")],
            )

        output = result.stdout + "\n" + result.stderr
        errors, warnings = self._parse_lint_output(output, source="typecheck")

        return LintResult(
            success=result.returncode == 0,
            errors=errors,
            warnings=warnings,
        )

    def run_all(
        self,
        repo_path: str,
        test_command: Optional[str] = None,
        lint_command: Optional[str] = None,
        typecheck_command: Optional[str] = None,
    ) -> dict[str, TestResult | LintResult]:
        """Run tests, lint, and typecheck.

        Returns:
            Dict with keys 'test', 'lint', 'typecheck' and their results.
        """
        results: dict[str, TestResult | LintResult] = {}

        results["test"] = self.run_tests(repo_path, test_command)
        results["lint"] = self.run_lint(repo_path, lint_command)
        results["typecheck"] = self.run_typecheck(repo_path, typecheck_command)

        return results

    # ── Private helpers ─────────────────────────────────────────────

    def _detect_test_command(self, repo_path: str) -> str:
        """Auto-detect the test command based on repo contents.

        Uses the currently running Python interpreter so the subprocess sees the
        same installed dependencies as the parent process.
        """
        root = Path(repo_path)
        py = sys.executable
        if (root / "pytest.ini").exists() or (root / "pyproject.toml").exists():
            return f'"{py}" -m pytest -x --tb=short -q'
        if (root / "setup.py").exists():
            return f'"{py}" -m pytest -x --tb=short -q'
        return f'"{py}" -m pytest -x --tb=short -q 2>/dev/null || "{py}" -m unittest discover -q'

    def _detect_lint_command(self, repo_path: str) -> str:
        """Auto-detect the lint command."""
        py = sys.executable
        return f'ruff check . 2>/dev/null || flake8 . --count --show-source --statistics 2>/dev/null || "{py}" -m py_compile $(find . -name "*.py") 2>/dev/null || true'

    def _detect_typecheck_command(self, repo_path: str) -> str:
        """Auto-detect the typecheck command."""
        return "mypy . --ignore-missing-imports --no-error-summary 2>/dev/null || true"

    def _parse_test_failures(self, output: str) -> list[TestFailure]:
        """Parse test output for failure information.

        Handles pytest and unittest output formats.
        """
        failures: list[TestFailure] = []

        for line in output.split("\n"):
            line = line.strip()

            # pytest format: FAILED test_file.py::test_name - ErrorType: message
            if line.startswith("FAILED "):
                parts = line[7:].split(" - ", 1)
                test_name = parts[0] if parts else line[7:]
                error_msg = parts[1] if len(parts) > 1 else "Test failed"
                file_path = test_name.split("::")[0] if "::" in test_name else ""

                failures.append(TestFailure(
                    test_name=test_name,
                    error_message=error_msg,
                    file_path=file_path,
                ))

            # pytest format: test_file.py::test_name ERROR
            elif " ERROR" in line and "::" in line:
                test_name = line.split(" ERROR")[0].strip()
                file_path = test_name.split("::")[0] if "::" in test_name else ""

                failures.append(TestFailure(
                    test_name=test_name,
                    error_message="Test errored",
                    file_path=file_path,
                ))

            # unittest format: FAIL: test_name (test_file.TestClass)
            elif line.startswith("FAIL: ") or line.startswith("ERROR: "):
                test_name = line.split(": ", 1)[1] if ": " in line else line
                failures.append(TestFailure(
                    test_name=test_name,
                    error_message=line.split(": ")[0],
                ))

            # AssertionError lines
            elif line.startswith("AssertionError:") or line.startswith("AssertionError "):
                if failures:
                    failures[-1].error_message = line

        return failures

    def _count_passed(self, output: str, failures: list[TestFailure]) -> int:
        """Try to count passed tests from output.

        Looks for pytest summary lines like 'X passed, Y failed'.
        """
        for line in output.split("\n"):
            line = line.strip()
            # pytest: "5 passed, 1 failed"
            if "passed" in line:
                parts = line.split()
                for i, part in enumerate(parts):
                    if part == "passed":
                        try:
                            return int(parts[i - 1])
                        except (ValueError, IndexError):
                            continue
        return 0

    def _parse_lint_output(
        self,
        output: str,
        source: str = "lint",
    ) -> tuple[list[LintError], list[LintError]]:
        """Parse linter/typechecker output into errors and warnings."""
        errors: list[LintError] = []
        warnings: list[LintError] = []

        for line in output.split("\n"):
            line = line.strip()
            if not line:
                continue

            # Common format: file:line:col: severity: message
            # e.g., "src/main.py:10:5: E501 line too long"
            parts = line.split(":", 3)
            if len(parts) >= 4:
                try:
                    file_path = parts[0].strip()
                    line_num = int(parts[1].strip())
                    col = int(parts[2].strip()) if parts[2].strip().isdigit() else 0
                    message = parts[3].strip()

                    severity = "error"
                    if "warning" in message.lower() or "W" in parts[3].strip()[:2]:
                        severity = "warning"

                    error = LintError(
                        file_path=file_path,
                        line_number=line_num,
                        column=col,
                        message=message,
                        severity=severity,
                        source=source,
                    )

                    if severity == "warning":
                        warnings.append(error)
                    else:
                        errors.append(error)

                except (ValueError, IndexError):
                    # Non-standard line format, store as generic error
                    if line and not line.startswith("Found") and not line.startswith("Checked"):
                        errors.append(LintError(
                            file_path="",
                            message=line,
                            source=source,
                        ))

        return errors, warnings
