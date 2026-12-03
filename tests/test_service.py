"""The agent service, with a stand-in model and the real mock API in process."""

import json
import shutil
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from chihozhwagroup import mockdata
from chihozhwagroup.api import create_app
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import Hit
from chihozhwagroup.service import create_service

FACTS = Path(__file__).parent.parent / "facts"
KEY = "test-harness-key-0123456789"


class NoDocuments:
    def search(self, query: str, k: int = 5) -> list[Hit]:
        return []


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
def world(template, tmp_path):
    copy = Path(shutil.copy(template, tmp_path / "db.sqlite"))
    db = sqlite3.connect(copy)
    customer_id, line_id, name, born, postcode = db.execute(
        """select c.customer_id, l.line_id, c.full_name, c.date_of_birth, c.billing_postcode
           from customers c join mobile_lines l using (customer_id)
           where l.status = 'active' and l.roaming_enabled = 0 limit 1"""
    ).fetchone()
    who = {"full_name": name, "date_of_birth": born, "billing_postcode": postcode}
    return TestClient(create_app(copy, FACTS, KEY)), db, customer_id, line_id, who


def service(world, replies: list[str]) -> TestClient:
    return TestClient(create_service(model(replies), NoDocuments(), world[0], KEY))


def test_a_message_gets_a_reply_with_its_timings(world):
    app = service(world, ["Hello, how can I help?"])
    started = app.post("/conversations", json={"customer_id": world[2]}).json()
    body = app.post(
        f"/conversations/{started['conversation_id']}/messages", json={"text": "hi"}
    ).json()
    assert (body["reply"], body["ended"], body["model_calls"]) == (
        "Hello, how can I help?",
        "replied",
        1,
    )
    assert body["pending_confirmations"] == []
    assert body["seconds"] >= 0
    assert app.get("/health").json() == {"status": "ok", "conversations": 1}


def test_a_change_waits_for_the_customers_own_confirmation(world):
    _, db, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    app = service(world, [call("verify_identity", **who), roaming, "Shall I switch it on?"])
    conversation = app.post("/conversations", json={"customer_id": customer_id}).json()[
        "conversation_id"
    ]
    body = app.post(f"/conversations/{conversation}/messages", json={"text": "roaming on"}).json()
    (pending,) = body["pending_confirmations"]
    assert "roaming" in pending["summary"].lower()
    state = "select roaming_enabled from mobile_lines where line_id = ?"
    assert db.execute(state, (line_id,)).fetchone()[0] == 0
    done = app.post(
        f"/conversations/{conversation}/confirmations/{pending['confirmation_id']}",
        json={"approve": True},
    )
    assert done.json()["status"] == "completed"
    assert db.execute(state, (line_id,)).fetchone()[0] == 1
    again = app.post(
        f"/conversations/{conversation}/confirmations/{pending['confirmation_id']}",
        json={"approve": True},
    )
    assert again.status_code == 404


def test_one_conversation_cannot_confirm_anothers_change(world):
    _, _, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    app = service(world, [call("verify_identity", **who), roaming, "Shall I?"])
    mine = app.post("/conversations", json={"customer_id": customer_id}).json()["conversation_id"]
    other = app.post("/conversations", json={"customer_id": customer_id}).json()["conversation_id"]
    body = app.post(f"/conversations/{mine}/messages", json={"text": "roaming on"}).json()
    confirmation = body["pending_confirmations"][0]["confirmation_id"]
    response = app.post(
        f"/conversations/{other}/confirmations/{confirmation}", json={"approve": True}
    )
    assert response.status_code == 404


def test_unknown_customers_and_conversations_are_refused(world):
    app = service(world, [])
    assert app.post("/conversations", json={"customer_id": "C999999"}).status_code == 404
    assert app.post("/conversations/nope/messages", json={"text": "hi"}).status_code == 404
    assert app.post("/conversations/nope/messages", json={"text": ""}).status_code == 422
