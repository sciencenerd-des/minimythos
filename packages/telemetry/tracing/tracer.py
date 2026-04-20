"""Lightweight distributed tracing for Mythos-Agent.

Provides Span-based tracing to track operation latency and causality
across modules. Traces are emitted as JSONL artifacts for post-hoc analysis.
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generator, Optional

from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Span:
    """A single trace span representing an operation.

    Attributes:
        span_id: Unique identifier for this span.
        trace_id: Identifier for the trace this span belongs to.
        parent_id: Parent span ID, or None for root spans.
        operation: Human-readable operation name.
        start_time: Monotonic start timestamp.
        end_time: Monotonic end timestamp (set on finish).
        status: Span status (started, ok, error).
        attributes: Key-value pairs for span metadata.
        events: Timestamped events within this span.
    """

    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    parent_id: Optional[str] = None
    operation: str = "unknown"
    start_time: float = field(default_factory=time.monotonic)
    end_time: Optional[float] = None
    status: str = "started"
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    def finish(self, status: str = "ok") -> None:
        """Mark this span as finished."""
        self.end_time = time.monotonic()
        self.status = status

    @property
    def duration_ms(self) -> Optional[float]:
        """Duration in milliseconds, or None if not finished."""
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000

    def add_event(self, name: str, **kwargs: Any) -> None:
        """Add a timestamped event to this span."""
        self.events.append(
            {
                "name": name,
                "timestamp": time.monotonic(),
                **kwargs,
            }
        )

    def set_attribute(self, key: str, value: Any) -> None:
        """Set a span attribute."""
        self.attributes[key] = value

    def to_dict(self) -> dict[str, Any]:
        """Serialize span to a dictionary."""
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_id": self.parent_id,
            "operation": self.operation,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events,
        }


class Tracer:
    """Tracer for creating and managing trace spans.

    Spans can be nested and are serialized to JSONL files for analysis.
    """

    def __init__(self, output_dir: Optional[str] = None) -> None:
        self._spans: list[Span] = []
        self._active_span: Optional[Span] = None
        self._output_dir = Path(output_dir) if output_dir else None
        if self._output_dir:
            self._output_dir.mkdir(parents=True, exist_ok=True)

    def start_span(
        self,
        operation: str,
        attributes: Optional[dict[str, Any]] = None,
    ) -> Span:
        """Start a new span, optionally nested under the active span.

        Args:
            operation: Human-readable operation name.
            attributes: Optional key-value metadata.

        Returns:
            The new Span instance.
        """
        parent_id = self._active_span.span_id if self._active_span else None
        trace_id = (
            self._active_span.trace_id if self._active_span else uuid.uuid4().hex[:16]
        )

        span = Span(
            parent_id=parent_id,
            trace_id=trace_id,
            operation=operation,
            attributes=attributes or {},
        )
        self._spans.append(span)
        return span

    @contextmanager
    def span(
        self,
        operation: str,
        **attributes: Any,
    ) -> Generator[Span, None, None]:
        """Context manager for a span. Automatically finishes on exit.

        Args:
            operation: Human-readable operation name.
            **attributes: Span attributes as keyword arguments.

        Yields:
            The active Span instance.
        """
        previous_span = self._active_span
        current = self.start_span(operation, attributes)
        self._active_span = current
        try:
            yield current
            current.finish("ok")
        except Exception as exc:
            current.finish("error")
            current.set_attribute("error.type", type(exc).__name__)
            current.set_attribute("error.message", str(exc))
            raise
        finally:
            self._active_span = previous_span

    def flush(self) -> None:
        """Write all completed spans to the output directory as JSONL."""
        if not self._output_dir:
            return

        output_file = (
            self._output_dir / f"trace_{uuid.uuid4().hex[:8]}.jsonl"
        )
        with open(output_file, "a") as f:
            for span in self._spans:
                if span.status != "started":
                    f.write(json.dumps(span.to_dict()) + "\n")
        logger.info(
            "traces_flushed",
            num_spans=len(self._spans),
            output_file=str(output_file),
        )
        self._spans = []

    def get_spans(self) -> list[Span]:
        """Return all recorded spans."""
        return list(self._spans)
