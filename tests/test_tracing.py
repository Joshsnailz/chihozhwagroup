"""Tracing: the spans the agent makes, and the canary test for redaction."""

import json
import shutil
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from chihozhwagroup import mockdata, tasks
from chihozhwagroup.api import create_app
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import Hit
from chihozhwagroup.tracing import REDACTED, RedactingExporter, Redactor, date_forms, provider

FACTS = Path(__file__).parent.parent / "facts"
CANARY = {
    "full_name": "Dr Zebedee Quillfeather",
    "date_of_birth": "1961-02-07",
    "email": "zebedee.canary@example.com",
    "billing_postcode": "XQ9 9ZQ",
}


class OneDocument:
    def search(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit("articles/roaming.html", "Roaming is switched on in your account.", 1.0)]


def call(name: str, **arguments) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


def model(replies: list[str]) -> OllamaClient:
    waiting = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        chunks = [
            {"message": {"role": "assistant", "content": waiting.pop(0)}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 2000, "eval_count": 9},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return OllamaClient("subject", num_ctx=12288, transport=httpx.MockTransport(handler))


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("mock")
    mockdata.build(FACTS, out, customers=200)
    return out / "customers.sqlite"


@pytest.fixture
def canary(template, tmp_path):
    """A database in which one customer's details appear nowhere else in the system."""
    copy = Path(shutil.copy(template, tmp_path / "db.sqlite"))
    db = sqlite3.connect(copy)
    customer_id, line_id, phone = db.execute(
        """select customer_id, line_id, phone_number from mobile_lines
           where status = 'active' and roaming_enabled = 0 limit 1"""
    ).fetchone()
    db.execute(
        "update customers set full_name = ?, date_of_birth = ?, email = ?, billing_postcode = ? "
        "where customer_id = ?",
        (*CANARY.values(), customer_id),
    )
    db.commit()
    api = TestClient(create_app(copy, FACTS, tasks.HARNESS_KEY))
    task = {
        "id": "canary-001",
        "kind": "roaming_on",
        "customer_id": customer_id,
        "line_id": line_id,
        "decision": "approve",
        "opening": "Switch roaming on please. I'm Dr Zebedee Quillfeather, born 7 February 1961, "
        "postcode xq99zq, email Zebedee.Canary@example.com.",
        "repeat": "It's Zebedee Quillfeather, 07/02/1961, XQ9 9ZQ.",
    }
    return api, db, task, phone


def play(canary, tracing) -> dict:
    api, db, task, phone = canary
    who = {
        "full_name": CANARY["full_name"],
        "date_of_birth": CANARY["date_of_birth"],
        "billing_postcode": CANARY["billing_postcode"],
    }
    replies = [
        call("search_knowledge_base", query="roaming for Zebedee Quillfeather"),
        call("verify_identity", **who),
        call("get_account"),
        call("set_roaming", line_id=task["line_id"], enabled=True),
        f"Thanks Dr Quillfeather. I can switch roaming on for {phone}. Is that right?",
        call("set_roaming", line_id=task["line_id"], enabled=True),
        f"Done, Zebedee. Roaming is on for {phone}, and I've emailed zebedee.canary@example.com.",
    ]
    tracer = tracing.get_tracer("test")
    return tasks.run_task(task, api, db, model(replies), OneDocument(), tracer)


def test_no_personal_detail_of_the_canary_customer_reaches_the_trace_file(canary, tmp_path):
    _, db, task, phone = canary
    redactor = Redactor()
    redactor.add_customer(db, task["customer_id"])
    tracing = provider(redactor, tmp_path / "traces.jsonl")
    row = play(canary, tracing)
    tracing.shutdown()
    assert row["success"] is True
    # The details did go through the agent: the unredacted conversation holds them.
    assert "Quillfeather" in json.dumps(row["conversation"])
    assert phone in json.dumps(row["conversation"])
    written = (tmp_path / "traces.jsonl").read_text(encoding="utf-8")
    folded = written.casefold().replace(" ", "")
    secrets = ["Zebedee", "Quillfeather", "zebedee.canary", "XQ99ZQ", "07/02/1961", phone]
    secrets += date_forms(CANARY["date_of_birth"])
    for secret in secrets:
        assert secret.casefold().replace(" ", "") not in folded, secret
    assert REDACTED in written
    # Ids and the work itself are still readable.
    assert task["line_id"] in written
    assert "set_roaming" in written


def test_the_trace_has_a_turn_with_its_model_and_tool_calls_under_it(canary):
    kept = InMemorySpanExporter()
    tracing = provider(Redactor())
    tracing.add_span_processor(SimpleSpanProcessor(RedactingExporter(kept, Redactor())))
    play(canary, tracing)
    spans = kept.get_finished_spans()
    names = [span.name for span in spans]
    assert (names.count("turn"), names.count("model"), names.count("tool")) == (2, 7, 5)
    turns = {span.context.span_id for span in spans if span.name == "turn"}
    assert all(span.parent.span_id in turns for span in spans if span.name != "turn")
    search = next(
        span for span in spans if span.attributes.get("tool.name") == "search_knowledge_base"
    )
    assert search.attributes["documents"] == ["articles/roaming.html"]
    first = next(span for span in spans if span.name == "model")
    assert (first.attributes["prompt_tokens"], first.attributes["output_tokens"]) == (2000, 9)


def test_an_email_address_is_removed_whoever_it_belongs_to():
    redactor = Redactor()
    assert redactor.text("write to someone.else@example.org today") == f"write to {REDACTED} today"
    redactor.add(["Ann Lee"])
    assert redactor.text("ANN  LEE called; Annabel Leeds did not") == (
        f"{REDACTED} called; Annabel Leeds did not"
    )
