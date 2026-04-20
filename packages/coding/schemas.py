"""Schemas for the coding agent system."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class FailureType(str, Enum):
    """Classification of failure types in the coding agent."""

    syntax_or_compile_failure = "syntax_or_compile_failure"
    failing_test = "failing_test"
    wrong_world_model = "wrong_world_model"
    wrong_plan = "wrong_plan"
    tool_misuse = "tool_misuse"
    retrieval_failure = "retrieval_failure"
    repeated_no_progress = "repeated_no_progress"
    invalid_assumption = "invalid_assumption"
    unsafe_patch = "unsafe_patch"
    environment_mismatch = "environment_mismatch"


class FileContent(BaseModel):
    """Content of a single file."""

    path: str
    content: str
    language: str
    line_count: int = 0


class RepoContext(BaseModel):
    """Structured repository context."""

    root_path: str
    file_tree: list[str] = Field(default_factory=list)
    relevant_files: list[FileContent] = Field(default_factory=list)
    language: str = "unknown"
    dependencies: list[str] = Field(default_factory=list)


class Patch(BaseModel):
    """A proposed code patch in unified diff format."""

    id: str
    file_path: str
    diff: str
    description: str = ""
    confidence: float = 0.5
    base_hash: str = ""


class PatchResult(BaseModel):
    """Result of applying a patch."""

    success: bool
    applied_files: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class TestFailure(BaseModel):
    """A single test failure."""

    test_name: str
    error_message: str
    traceback: str = ""
    file_path: str = ""
    line_number: int = 0


class TestResult(BaseModel):
    """Result of running tests."""

    success: bool
    total: int = 0
    passed: int = 0
    failed: int = 0
    errors: list[str] = Field(default_factory=list)
    failures: list[TestFailure] = Field(default_factory=list)
    runtime_seconds: float = 0.0


class LintError(BaseModel):
    """A single lint or type error."""

    file_path: str
    line_number: int = 0
    column: int = 0
    message: str
    severity: str = "error"
    source: str = "lint"


class LintResult(BaseModel):
    """Result of running lint/typecheck."""

    success: bool
    errors: list[LintError] = Field(default_factory=list)
    warnings: list[LintError] = Field(default_factory=list)


class DiagnosticError(BaseModel):
    """A parsed diagnostic error."""

    file_path: str = ""
    line_number: int = 0
    column: int = 0
    message: str
    severity: str = "error"
    source: str = "unknown"


class Diagnostics(BaseModel):
    """Parsed diagnostics from test/lint/typecheck output."""

    failure_type: FailureType = FailureType.failing_test
    errors: list[DiagnosticError] = Field(default_factory=list)
    summary: str = ""


class Task(BaseModel):
    """A coding task specification."""

    task_id: str
    description: str
    repo_path: str = ""
    target_files: list[str] = Field(default_factory=list)
    test_command: Optional[str] = None
    lint_command: Optional[str] = None
    typecheck_command: Optional[str] = None
    max_retries: int = 10


class Plan(BaseModel):
    """A proposed action plan."""

    id: str
    actions: list[dict] = Field(default_factory=list)
    expected_outcomes: list[str] = Field(default_factory=list)
    confidence: float = 0.5
    source: str = "manual"


class RepairResult(BaseModel):
    """Result of a full repair loop."""

    success: bool
    total_attempts: int = 0
    final_patch: Optional[Patch] = None
    reflections: list[dict] = Field(default_factory=list)
    test_results: list[TestResult] = Field(default_factory=list)
    stopped_reason: str = "max_retries"
    total_runtime_seconds: float = 0.0
