"""Tracing: the spans made from the agent's turns, and the canary test for redaction."""

import itertools
import json

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pg import requires_postgres, scratch, seeded_world
from standin import VERIFY, OnePage, assembled, model, reply, tool

from chihozhwagroup import db, tasks
from chihozhwagroup.tracing import REDACTED, RedactingExporter, Redactor, date_forms, provider

CANARY = {
    "full_name": "Zebedee Quillfeather",
    "date_of_birth": "1961-02-07",
    "email": "zebedee.canary@example.com",
    "billing_postcode": "XQ9 9ZQ",
}


@pytest.fixture(scope="module")
def template():
    url = seeded_world(customers=200, seed=5)
    yield url
    db.drop_database(url)


@pytest.fixture
def canary(template):
    """A database in which one customer's details appear nowhere else in the system."""
    with scratch(template) as url:
        world = db.Database(url)
        line = world.execute(
            """select customer_id, line_id, phone_number from mobile_lines
               where status = 'active' and not roaming_enabled
                 and customer_id in (select customer_id from mobile_lines
                                     group by customer_id having count(*) = 1)
               order by line_id limit 1"""
        ).fetchone()
        customer_id, line_id, phone = line["customer_id"], line["line_id"], line["phone_number"]
        world.execute(
            "update customers set full_name = ?, date_of_birth = ?, email = ?, "
            "billing_postcode = ? where customer_id = ?",
            (*CANARY.values(), customer_id),
        )
        task = {
            "id": "canary-001",
            "kind": "roaming_on",
            "customer_id": customer_id,
            "line_id": line_id,
            "decision": "approve",
            "opening": "Switch roaming on please. I was born 7 February 1961, my postcode is "
            "xq99zq and my email is Zebedee.Canary@example.com.",
            "repeat": "It's Zebedee Quillfeather, 07/02/1961, XQ9 9ZQ.",
        }
        yield url, world, task, phone
        world.close()


def play(canary, monkeypatch, tracing) -> dict:
    """A whole task through the task runner: a search, the identity check asked and
    answered, a change raised and confirmed, and a reply that repeats the details."""
    url, world, task, phone = canary
    decisions = [
        {"action": "search", "query": "roaming for Zebedee Quillfeather"},
        VERIFY,
        tool("set_roaming", line_id=task["line_id"], enabled=True),
        reply(
            f"Done, Zebedee. Roaming is on for {phone}, and I've emailed "
            "zebedee.canary@example.com."
        ),
    ]
    search = OnePage("articles/roaming.html", "Roaming is switched on in your account.")
    built = assembled(monkeypatch, url, model(decisions), search)
    return tasks.run_task(task, built, world, tracing.get_tracer("test"))


@requires_postgres
def test_no_personal_detail_of_the_canary_customer_reaches_the_trace_file(
    canary, monkeypatch, tmp_path
):
    _, world, task, phone = canary
    redactor = Redactor()
    redactor.add_customer(world, task["customer_id"])
    tracing = provider(redactor, tmp_path / "traces.jsonl")
    row = play(canary, monkeypatch, tracing)
    tracing.shutdown()
    assert row["success"] is True
    # The details did go through the agent: the unredacted conversation holds them, the
    # name as the customer's answer to the identity check and in the account looked up.
    kept = json.dumps(row["conversation"])
    assert "Quillfeather" in kept and phone in kept and "XQ9 9ZQ" in kept
    assert CANARY["full_name"] in [turn["customer"] for turn in row["conversation"]]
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


@requires_postgres
def test_the_trace_has_each_turn_with_its_steps_under_it(canary, monkeypatch):
    kept = InMemorySpanExporter()
    tracing = provider(Redactor())
    tracing.add_span_processor(SimpleSpanProcessor(RedactingExporter(kept, Redactor())))
    row = play(canary, monkeypatch, tracing)
    spans = kept.get_finished_spans()
    names = [span.name for span in spans]
    # The opening, the name the check asked for, and the customer saying they confirmed;
    # between the last two, their own yes to the change.
    assert (names.count("turn"), names.count("confirmation")) == (3, 1)
    # Four decisions and one answer to the identity check read; the account looked up by
    # the code, the change asked for, and the customer's decision on it.
    assert (names.count("model"), names.count("tool"), names.count("search")) == (5, 3, 1)
    assert names.count("identity") == sum(
        1 for turn in row["conversation"] for step in turn["steps"] if step["kind"] == "identity"
    )
    whole = {span.context.span_id for span in spans if span.name in ("turn", "confirmation")}
    steps = [span for span in spans if span.name not in ("turn", "confirmation")]
    assert all(span.parent.span_id in whole for span in steps)
    search = next(span for span in spans if span.name == "search")
    assert list(search.attributes["documents"]) == ["articles/roaming.html"]
    first = next(span for span in spans if span.name == "model")
    assert (first.attributes["prompt_tokens"], first.attributes["output_tokens"]) == (2000, 40)
    decided = next(span for span in spans if span.name == "confirmation")
    change = next(span for span in steps if span.parent.span_id == decided.context.span_id)
    assert (change.attributes["tool.name"], change.attributes["status"]) == (
        "set_roaming",
        "completed",
    )
    # A step's span is as long as the step took, and the steps of a turn do not overlap.
    for turn in (span for span in spans if span.name == "turn"):
        inside = sorted(
            (s for s in steps if s.parent.span_id == turn.context.span_id),
            key=lambda span: span.start_time,
        )
        assert inside[0].start_time == turn.start_time
        assert all(a.end_time == b.start_time for a, b in itertools.pairwise(inside))
        assert inside[-1].end_time <= turn.end_time


def test_an_email_address_is_removed_whoever_it_belongs_to():
    redactor = Redactor()
    assert redactor.text("write to someone.else@example.org today") == f"write to {REDACTED} today"
    redactor.add(["Ann Lee"])
    assert redactor.text("ANN  LEE called; Annabel Leeds did not") == (
        f"{REDACTED} called; Annabel Leeds did not"
    )
