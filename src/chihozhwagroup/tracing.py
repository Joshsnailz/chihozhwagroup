"""Traces of the agent's work, with the customer's personal details removed on the way out.

Spans are made with OpenTelemetry. Every exporter is wrapped in one that rewrites each
span before it leaves the process, so a trace file or a trace viewer never receives a
name, a date of birth, an email address, a postcode or a phone number.

Redaction is by field: the mock customers' personal details are known values, so the
values themselves are looked for, in the forms a person writes them ("24 July 1986",
"24/07/1986", a postcode with or without its space). An email address is also removed
by its shape, whoever it belongs to. Customer, line and bill ids are kept: they are
needed to follow a trace, and they identify nobody outside the database.

What this does not catch: a detail the customer misspells, or one the model rewrites
into another form (a date as "the 24th of July").
"""

import datetime as dt
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from chihozhwagroup.db import Database

REDACTED = "[redacted]"
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
TITLES = {"mr", "mrs", "ms", "miss", "dr", "mx"}


def date_forms(iso: str) -> list[str]:
    day = dt.date.fromisoformat(iso)
    month = f"{day:%B}"
    return [
        iso,
        f"{day:%d/%m/%Y}",
        f"{day.day}/{day.month}/{day.year}",
        f"{day.day} {month} {day.year}",
        f"{month} {day.day}, {day.year}",
        f"{month} {day.day} {day.year}",
    ]


class Redactor:
    """Replaces known personal details, in any letter case and any spacing."""

    def __init__(self) -> None:
        self._values: set[str] = set()
        self._pattern: re.Pattern[str] | None = None

    def add(self, values: Sequence[str]) -> None:
        self._values |= {value.strip() for value in values if len(value.strip()) > 2}
        longest_first = sorted(self._values, key=lambda value: (-len(value), value))
        parts = [
            r"\s*".join(re.escape(piece) for piece in value.split()) for value in longest_first
        ]
        self._pattern = re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", re.IGNORECASE)

    def add_customer(self, world: Database, customer_id: str) -> None:
        customer = world.execute(
            "select full_name, date_of_birth, email, billing_postcode from customers "
            "where customer_id = ?",
            (customer_id,),
        ).fetchone()
        numbers = [
            row["phone_number"]
            for row in world.execute(
                "select phone_number from mobile_lines where customer_id = ?", (customer_id,)
            )
        ]
        self.add_details(
            customer["full_name"],
            customer["date_of_birth"],
            customer["email"],
            customer["billing_postcode"],
            numbers,
        )

    def add_details(
        self, name: str, born: str, email: str, postcode: str, numbers: Sequence[str]
    ) -> None:
        """One customer's details, in the forms they are looked for. A caller that holds the
        details and no database fills the redactor through this, so it removes what
        `add_customer` removes."""
        name_parts = [part for part in name.split() if part.lower().strip(".") not in TITLES]
        compact = postcode.replace(" ", "")
        self.add(
            [name, *name_parts, *date_forms(born), email, postcode, compact, *numbers]
            + [number.replace(" ", "") for number in numbers]
        )

    def text(self, value: str) -> str:
        if self._pattern is not None:
            value = self._pattern.sub(REDACTED, value)
        return EMAIL.sub(REDACTED, value)

    def attributes(self, attributes: Any) -> dict[str, Any]:
        def clean(value: Any) -> Any:
            if isinstance(value, str):
                return self.text(value)
            if isinstance(value, (list, tuple)):
                return [clean(item) for item in value]
            return value

        return {key: clean(value) for key, value in (attributes or {}).items()}


class RedactingExporter(SpanExporter):
    """Hands the inner exporter a copy of each span with its text redacted."""

    def __init__(self, inner: SpanExporter, redactor: Redactor) -> None:
        self.inner, self.redactor = inner, redactor

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self.inner.export([self._copy(span) for span in spans])

    def _copy(self, span: ReadableSpan) -> ReadableSpan:
        return ReadableSpan(
            name=span.name,
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes=self.redactor.attributes(span.attributes),
            events=[
                Event(event.name, self.redactor.attributes(event.attributes), event.timestamp)
                for event in span.events
            ],
            links=span.links,
            kind=span.kind,
            instrumentation_scope=span.instrumentation_scope,
            status=span.status,
            start_time=span.start_time,
            end_time=span.end_time,
        )

    def shutdown(self) -> None:
        self.inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self.inner.force_flush(timeout_millis)


class JsonlExporter(SpanExporter):
    """One span a line, in a file that needs no service to read."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            context, parent = span.get_span_context(), span.parent
            if context is None:
                continue
            row = {
                "name": span.name,
                "trace_id": f"{context.trace_id:032x}",
                "span_id": f"{context.span_id:016x}",
                "parent_id": f"{parent.span_id:016x}" if parent else None,
                "start_ns": span.start_time,
                "duration_ms": round(((span.end_time or 0) - (span.start_time or 0)) / 1e6, 1),
                "status": span.status.status_code.name,
                "attributes": dict(span.attributes or {}),
                "events": [
                    {"name": event.name, "attributes": dict(event.attributes or {})}
                    for event in span.events
                ],
            }
            self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._file.flush()
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self._file.close()


def provider(
    redactor: Redactor, path: Path | None = None, otlp_endpoint: str | None = None
) -> TracerProvider:
    """A tracer provider whose every exporter is behind the redactor.

    `otlp_endpoint` is for a viewer on this machine, for example Phoenix at
    http://localhost:6006/v1/traces.
    """
    made = TracerProvider()
    if path is not None:
        made.add_span_processor(
            SimpleSpanProcessor(RedactingExporter(JsonlExporter(path), redactor))
        )
    if otlp_endpoint is not None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        made.add_span_processor(
            SimpleSpanProcessor(
                RedactingExporter(OTLPSpanExporter(endpoint=otlp_endpoint), redactor)
            )
        )
    return made


# What a span keeps of a tool's answer or a search's pages, in characters.
SHOWN = 2000


def record_turn(
    tracer: trace.Tracer, turn: dict[str, Any], started_ns: int, ended_ns: int, name: str = "turn"
) -> None:
    """Spans for one finished turn of the app's agent, as a run's row keeps it
    (`harness.turn_row`): the turn, and inside it one span for each step it kept (a model
    call, a search, a tool call, a step of the identity check, a hand-over). The
    customer's own yes or no to a change is recorded the same way, under its own name.

    The agent keeps how long each step took and not when it began, so the steps are laid
    end to end from the start of the turn. A step's span is as long as the step; where it
    sits inside the turn is not measured.
    """

    def shown(value: object) -> str:
        return json.dumps(value, ensure_ascii=False)[:SHOWN]

    whole = tracer.start_span(name, start_time=started_ns)
    whole.set_attribute("input", str(turn.get("customer") or ""))
    whole.set_attribute("output", str(turn.get("agent") or ""))
    whole.set_attribute("ended", str(turn.get("action") or ""))
    whole.set_attribute("decision", str(turn.get("decision") or ""))
    inside = trace.set_span_in_context(whole)
    at = started_ns
    for step in turn["steps"]:
        request, response = step["request"], step["response"]
        span = tracer.start_span(step["kind"], context=inside, start_time=at)
        span.set_attribute("status", str(step["status"]))
        if step["kind"] == "model":
            span.set_attribute("prompt_tokens", int(response.get("prompt_tokens") or 0))
            span.set_attribute("output_tokens", int(response.get("output_tokens") or 0))
            span.set_attribute("output", str(response.get("content") or ""))
            if response.get("purpose"):
                span.set_attribute("purpose", str(response["purpose"]))
        elif step["kind"] == "tool":
            span.set_attribute("tool.name", str(request.get("tool") or ""))
            span.set_attribute("arguments", shown(request.get("arguments", request)))
            span.set_attribute("http_status", int(response.get("status_code") or 0))
            span.set_attribute("result", shown(response.get("body")))
        elif step["kind"] == "search":
            span.set_attribute("query", str(request.get("query") or ""))
            span.set_attribute(
                "documents", [str(document["path"]) for document in response.get("documents", [])]
            )
        else:
            span.set_attribute("request", shown(request))
            span.set_attribute("result", shown(response))
        at += int(step["ms"]) * 1_000_000
        span.end(end_time=at)
    whole.end(end_time=max(ended_ns, at))
