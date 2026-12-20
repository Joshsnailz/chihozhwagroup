"""The one builder of the support app's agent, and the record of what a run was made by."""

import argparse
import datetime as dt
import inspect
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pg import requires_postgres, scratch, seeded_world
from standin import FACTS, MODEL, NoPages, model

from chihozhwagroup import api, assembly, config, conversation, db, provenance, server
from chihozhwagroup.conversation import NUM_CTX, Assistant, HttpWorld, brief, describe_tools
from chihozhwagroup.facts import load_all, today_of
from chihozhwagroup.mockdata import NOON
from chihozhwagroup.ollama import OllamaClient


@pytest.fixture(scope="module")
def template():
    url = seeded_world(customers=20, seed=3)
    yield url
    db.drop_database(url)


@pytest.fixture
def world(template):
    with scratch(template) as url:
        yield url


def stand_ins(monkeypatch) -> None:
    monkeypatch.setattr(assembly, "OllamaClient", lambda *a, **k: model([]))
    monkeypatch.setattr(assembly, "make_retriever", lambda *a, **k: NoPages())


def by_hand(url: str) -> Assistant:
    """The agent put together piece by piece from the facts, with no builder."""
    areas = load_all(FACTS)
    today = today_of(areas)
    customers = HttpWorld(TestClient(api.create_app(url, FACTS, "key")), "key")
    client = OllamaClient(MODEL, num_ctx=NUM_CTX, base_url="http://localhost:1", keep_alive="30m")
    return Assistant(
        client,
        customers,
        NoPages(),
        api.teams_of(areas),
        today,
        staffed=server.staffed_clock(areas, dt.datetime.combine(today, NOON)),
        facts_brief=brief(areas),
    )


@requires_postgres
def test_the_builder_gives_the_agent_its_parts_give_word_for_word(monkeypatch, world):
    stand_ins(monkeypatch)
    built = assembly.assemble(world, FACTS, MODEL, "http://localhost:1")
    plain = by_hand(world)
    assert built.assistant.system == plain.system
    assert describe_tools(built.assistant.tools) == describe_tools(plain.tools)
    assert built.assistant.schema == plain.schema
    assert built.assistant.settings() == plain.settings()
    assert built.assistant.teams == plain.teams and built.assistant.today == built.today
    assert assembly.agent_hashes(built.assistant) == {
        "conversation_code_sha256": assembly.sha256(inspect.getsource(conversation)),
        "system_prompt_sha256": assembly.sha256(plain.system),
        "tool_descriptions_sha256": assembly.sha256(describe_tools(plain.tools)),
        "decision_schema_sha256": assembly.sha256(json.dumps(plain.schema, sort_keys=True)),
    }
    # The key to the customer API's routes that are not tools is the one the agent holds.
    opened = built.api.post(
        "/harness/sessions",
        headers={"X-Harness-Key": built.harness_key},
        json={"customer_id": "C000001"},
    )
    assert opened.status_code == 200


@requires_postgres
def test_the_server_serves_the_agent_the_builder_gives(monkeypatch, world):
    stand_ins(monkeypatch)
    served: list[Assistant] = []
    monkeypatch.setattr(config, "database_url", lambda: world)
    monkeypatch.setattr(
        server, "create_app", lambda store, assistant, **named: served.append(assistant)
    )
    args = argparse.Namespace(
        facts=FACTS,
        model=MODEL,
        base_url="http://localhost:1",
        rerank=None,
        whisper_model=Path("no-model.bin"),
        piper_voice=Path("no-voice.onnx"),
        whisper_idle_minutes=30,
    )
    server.build(args)
    built = assembly.assemble(world, FACTS, MODEL, "http://localhost:1")
    assert assembly.agent_hashes(served[0]) == assembly.agent_hashes(built.assistant)
    assert served[0].settings() == built.assistant.settings()


@requires_postgres
def test_what_a_run_was_made_by_changes_with_the_instructions_the_facts_and_the_documents(
    monkeypatch, world, tmp_path
):
    stand_ins(monkeypatch)
    url = world
    assistant = assembly.assemble(url, FACTS, MODEL, "http://localhost:1").assistant
    made = assembly.produced_by(assistant, FACTS, url, None)
    assert set(made) == {
        "conversation_code_sha256",
        "system_prompt_sha256",
        "tool_descriptions_sha256",
        "decision_schema_sha256",
        "facts_sha256",
        "kb_documents",
        "reranker_sha256",
    }
    assert made["facts_sha256"] == provenance.file_hash(FACTS)
    assert (made["kb_documents"]["documents"], made["reranker_sha256"]) == (0, None)
    assert made == assembly.produced_by(assistant, FACTS, url, None)
    # A reranker is named by the hash of its folder.
    folder = tmp_path / "reranker"
    folder.mkdir()
    (folder / "model.onnx").write_bytes(b"weights")
    with_reranker = assembly.produced_by(assistant, FACTS, url, folder)
    assert with_reranker["reranker_sha256"] == provenance.file_hash(folder)
    # A document the database gains, or one whose text changed, is another knowledge base.
    held = db.Database(url)
    page = ("a", "docs/a.txt", "text", b"A page.", "A page.", assembly.sha256("A page."))
    held.execute(
        "insert into kb.documents (doc_id, path, format, body, text, sha256) "
        "values (?, ?, ?, ?, ?, ?)",
        page,
    )
    gained = assembly.documents_hash(url)
    assert gained["documents"] == 1 and gained["sha256"] != made["kb_documents"]["sha256"]
    assert assembly.document_hashes(url) == {"docs/a.txt": assembly.sha256("A page.")}
    held.execute("update kb.documents set sha256 = ? where doc_id = ?", ("0" * 64, "a"))
    assert assembly.documents_hash(url)["sha256"] != gained["sha256"]
    held.close()
    # Other instructions are another agent.
    assistant.system += "\nBe brief."
    changed = assembly.produced_by(assistant, FACTS, url, None)
    assert changed["system_prompt_sha256"] != made["system_prompt_sha256"]
    assert changed["tool_descriptions_sha256"] == made["tool_descriptions_sha256"]
