"""Diagnostics parser for the coding agent.

Parses and classifies errors from test/lint/typecheck output into
structured diagnostics with failure type classification.
"""

from __future__ import annotations

import re
from typing import Optional

from packages.coding.schemas import (
    Diagnostics,
    DiagnosticError,
    FailureType,
    TestResult,
    LintResult,
)
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class DiagnosticsParser:
    """Parses and classifies errors from test/lint/typecheck output.

    Converts raw output into structured Diagnostics with:
    - Classified failure type
    - Parsed error locations
    - Summary description

    Usage:
        parser = DiagnosticsParser()
        diag = parser.parse_test_output(test_result)
        print(diag.failure_type, diag.summary)
    """

    def parse_test_output(
        self,
        test_result: TestResult,
    ) -> Diagnostics:
        """Parse test results into structured diagnostics.

        Args:
            test_result: TestResult from TestRunner.

        Returns:
            Diagnostics with classified failure type and parsed errors.
        """
        if test_result.success:
            return Diagnostics(
                failure_type=FailureType.failing_test,
                errors=[],
                summary="All tests passed",
            )

        errors: list[DiagnosticError] = []
        for failure in test_result.failures:
            errors.append(DiagnosticError(
                file_path=failure.file_path,
                line_number=failure.line_number,
                message=failure.error_message,
                severity="error",
                source="test",
            ))

        # Also parse raw output for additional errors
        for err_str in test_result.errors:
            parsed = self._parse_error_strings(err_str, source="test")
            errors.extend(parsed)

        summary = self._make_test_summary(test_result, errors)
        failure_type = self._classify_test_failure(test_result, errors)

        return Diagnostics(
            failure_type=failure_type,
            errors=errors,
            summary=summary,
        )

    def parse_lint_output(
        self,
        lint_result: LintResult,
    ) -> Diagnostics:
        """Parse lint results into structured diagnostics.

        Args:
            lint_result: LintResult from TestRunner.

        Returns:
            Diagnostics with classified failure type.
        """
        errors: list[DiagnosticError] = []

        for lint_err in lint_result.errors:
            errors.append(DiagnosticError(
                file_path=lint_err.file_path,
                line_number=lint_err.line_number,
                column=lint_err.column,
                message=lint_err.message,
                severity=lint_err.severity,
                source=lint_err.source,
            ))

        for lint_warn in lint_result.warnings:
            errors.append(DiagnosticError(
                file_path=lint_warn.file_path,
                line_number=lint_warn.line_number,
                column=lint_warn.column,
                message=lint_warn.message,
                severity="warning",
                source=lint_warn.source,
            ))

        # Classify
        has_syntax = any(
            "syntax" in e.message.lower() or "E999" in e.message
            for e in errors
        )
        failure_type = (
            FailureType.syntax_or_compile_failure
            if has_syntax
            else FailureType.failing_test
        )

        summary = (
            f"Lint: {len(lint_result.errors)} errors, {len(lint_result.warnings)} warnings"
        )

        return Diagnostics(
            failure_type=failure_type,
            errors=errors,
            summary=summary,
        )

    def classify_failure(
        self,
        diagnostics: Diagnostics,
        attempt_history: Optional[list] = None,
    ) -> FailureType:
        """Classify the failure type given diagnostics and attempt history.

        Uses heuristics based on error patterns and attempt history to
        determine the most likely failure type.

        Args:
            diagnostics: Current diagnostics.
            attempt_history: Previous attempt results for pattern detection.

        Returns:
            Classified FailureType.
        """
        # Check for repeated no-progress
        if attempt_history and len(attempt_history) >= 3:
            recent_types = [
                getattr(a, "failure_type", None) for a in attempt_history[-3:]
            ]
            if all(t == diagnostics.failure_type for t in recent_types):
                return FailureType.repeated_no_progress

        # Check error messages for patterns
        error_messages = " ".join(e.message.lower() for e in diagnostics.errors)

        if any(
            kw in error_messages
            for kw in ["syntaxerror", "indentationerror", "taberror", "parse error"]
        ):
            return FailureType.syntax_or_compile_failure

        if any(
            kw in error_messages
            for kw in ["importerror", "modulenotfound", "no module named"]
        ):
            return FailureType.environment_mismatch

        if any(
            kw in error_messages
            for kw in ["typeerror", "attributeerror", "keyerror", "indexerror"]
        ):
            return FailureType.invalid_assumption

        return diagnostics.failure_type

    # ── Private helpers ─────────────────────────────────────────────

    def _parse_error_strings(
        self,
        text: str,
        source: str = "unknown",
    ) -> list[DiagnosticError]:
        """Parse arbitrary error text for file:line:col patterns."""
        errors: list[DiagnosticError] = []

        # Match patterns like "File "path", line N" (Python traceback)
        traceback_pattern = re.compile(
            r'File\s+"([^"]+)",\s+line\s+(\d+)',
        )
        for match in traceback_pattern.finditer(text):
            errors.append(DiagnosticError(
                file_path=match.group(1),
                line_number=int(match.group(2)),
                message="Traceback location",
                source=source,
            ))

        # Match patterns like "path:line:col: message" (ruff, flake8, mypy)
        file_line_pattern = re.compile(
            r'^([^\s:]+):(\d+):(\d+)?:\s*(.+)$',
            re.MULTILINE,
        )
        for match in file_line_pattern.finditer(text):
            errors.append(DiagnosticError(
                file_path=match.group(1),
                line_number=int(match.group(2)),
                column=int(match.group(3) or 0),
                message=match.group(4),
                source=source,
            ))

        return errors

    def _classify_test_failure(
        self,
        test_result: TestResult,
        errors: list[DiagnosticError],
    ) -> FailureType:
        """Classify failure type from test results."""
        if not errors:
            return FailureType.failing_test

        error_text = " ".join(e.message.lower() for e in errors)

        if any(kw in error_text for kw in ["syntaxerror", "compilation", "parse"]):
            return FailureType.syntax_or_compile_failure

        if any(kw in error_text for kw in ["import", "module", "not found"]):
            return FailureType.environment_mismatch

        return FailureType.failing_test

    def _make_test_summary(
        self,
        test_result: TestResult,
        errors: list[DiagnosticError],
    ) -> str:
        """Create a human-readable summary of test diagnostics."""
        parts: list[str] = []

        if test_result.total > 0:
            parts.append(f"{test_result.passed}/{test_result.total} tests passed")
        if test_result.failed > 0:
            parts.append(f"{test_result.failed} tests failed")
        if errors:
            files = set(e.file_path for e in errors if e.file_path)
            if files:
                parts.append(f"affected files: {', '.join(sorted(files)[:5])}")

        return "; ".join(parts) if parts else "Tests failed (no details available)"
