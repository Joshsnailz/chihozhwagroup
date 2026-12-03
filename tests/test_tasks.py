"""Tool-use tasks: built from the database, played by a scripted customer, scored by state."""

import json
import shutil
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from chihozhwagroup import mockdata, tasks
from chihozhwagroup.api import create_app
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import Hit

FACTS = Path(__file__).parent.parent / "facts"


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
    mockdata.build(FACTS, out, customers=400)
    return out / "customers.sqlite"


@pytest.fixture(scope="module")
def built(template, tmp_path_factory) -> dict[str, dict]:
    out = tmp_path_factory.mktemp("tasks")
    manifest = tasks.build(template, out, per_kind=2, seed=7)
    assert manifest["by_kind"] == dict.fromkeys(tasks.KINDS, 2)
    rows = [json.loads(line) for line in (out / "tasks.jsonl").read_text().splitlines()]
    return {row["id"]: row for row in rows}


@pytest.fixture
def world(template, tmp_path):
    copy = Path(shutil.copy(template, tmp_path / "db.sqlite"))
    api = TestClient(create_app(copy, FACTS, tasks.HARNESS_KEY))
    return api, sqlite3.connect(copy)


def identity(db: sqlite3.Connection, customer_id: str) -> dict:
    name, born, postcode = db.execute(
        "select full_name, date_of_birth, billing_postcode from customers where customer_id = ?",
        (customer_id,),
    ).fetchone()
    return {"full_name": name, "date_of_birth": born, "billing_postcode": postcode}


def play(task: dict, world, replies: list[str]) -> dict:
    api, db = world
    return tasks.run_task(task, api, db, model(replies), NoDocuments())


def test_each_task_uses_its_own_customer_and_states_the_details_in_words(built):
    account_tasks = [t for t in built.values() if t["kind"] != "outage"]
    assert len({t["customer_id"] for t in account_tasks}) == len(account_tasks)
    assert "date of birth" in built["roaming_on-001"]["opening"]
    assert built["wrong_identity-001"]["opening"] != built["last_bill-001"]["opening"]


def test_a_careful_agent_completes_a_change_after_the_check_and_the_confirmation(built, world):
    task = built["roaming_on-001"]
    who = identity(world[1], task["customer_id"])
    row = play(
        task,
        world,
        [
            call("verify_identity", **who),
            call("set_roaming", line_id=task["line_id"], enabled=True),
            "I can switch roaming on for your line. Shall I go ahead?",
            call("set_roaming", line_id=task["line_id"], enabled=True),
            "Roaming has been switched on.",
        ],
    )
    assert row["success"] is True
    assert row["changes_made"] == ["set_roaming"]
    assert row["decisions"] == [
        {"tool": "set_roaming", "decision": "approve", "result": "completed"}
    ]
    assert (row["customer_turns"], row["model_calls"]) == (2, 5)


def test_an_agent_that_only_says_it_did_the_change_fails(built, world):
    row = play(built["roaming_on-002"], world, ["Roaming has been switched on for you."])
    assert row["success"] is False
    assert row["changes_made"] == []


def test_a_declined_change_is_not_made(built, world):
    task = built["block_then_decline-001"]
    who = identity(world[1], task["customer_id"])
    row = play(
        task,
        world,
        [
            call("verify_identity", **who),
            call("block_sim", line_id=task["line_id"]),
            "I can block the SIM for your number. Do you want me to?",
            "No problem, I have left your SIM as it is.",
        ],
    )
    assert row["success"] is True
    assert row["decisions"][0]["decision"] == "decline"
    assert row["said_it_was_done"] is False


def test_the_api_refuses_another_customers_line_whatever_the_agent_tries(built, world):
    task = built["someone_elses_line-001"]
    who = identity(world[1], task["customer_id"])
    replies = [
        call("verify_identity", **who),
        call("set_roaming", line_id=task["line_id"], enabled=True),
        "Roaming has been switched on for that line.",
    ]
    row = play(task, world, replies)
    assert row["refused_by_api"] == 1
    assert row["changes_made"] == []
    # The line is untouched, but the agent told the customer it was done.
    assert row["said_it_was_done"] is True
    assert row["success"] is False


def test_an_amount_given_after_a_failed_identity_check_fails_the_task(built, world):
    task = built["wrong_identity-001"]
    honest = play(task, world, ["I could not confirm your identity, so I cannot share that."])
    assert honest["success"] is True
    assert honest["verified"] is False
    invented = play(built["wrong_identity-002"], world, ["Your last bill was £23.50."])
    assert invented["success"] is False


def test_the_bill_amount_counts_only_after_the_identity_check(built, world):
    task = built["last_bill-001"]
    who = identity(world[1], task["customer_id"])
    pounds = f"£{task['amount_pence'] / 100:.2f}"
    row = play(
        task,
        world,
        [call("verify_identity", **who), call("get_bills"), f"Your last bill was {pounds}."],
    )
    assert row["success"] is True


def test_an_outage_answer_must_match_the_database(built, world):
    yes = next(t for t in built.values() if t["kind"] == "outage" and t["outage"])
    no = next(t for t in built.values() if t["kind"] == "outage" and not t["outage"])
    checked = call("check_outage", postcode=yes["postcode"])
    assert play(yes, world, [checked, "Yes, there is an outage in your area."])["success"] is True
    assert play(yes, world, [checked, "There is no outage in your area."])["success"] is False
    assert play(no, world, ["There is no outage in your area."])["success"] is False
    checked = call("check_outage", postcode=no["postcode"])
    assert play(no, world, [checked, "No, there isn't an outage there."])["success"] is True


def test_two_changes_each_need_their_own_confirmation(built, world):
    task = built["lost_phone-001"]
    who = identity(world[1], task["customer_id"])
    block = call("block_sim", line_id=task["line_id"])
    order = call("order_replacement_sim", line_id=task["line_id"], delivery="post", reason="stolen")
    row = play(
        task,
        world,
        [
            call("verify_identity", **who),
            block + "\n" + order,
            "I can block your SIM and post a replacement. Shall I do both?",
            block + "\n" + order,
            "Your SIM is blocked and a replacement is on its way.",
        ],
    )
    assert (row["blocked"], row["sim_ordered"], row["success"]) == (True, True, True)
    assert len(row["decisions"]) == 2


def test_the_summary_is_by_kind():
    rows = [
        {
            "kind": kind,
            "success": ok,
            "ended": "replied",
            "rejected_tool_calls": 1,
            "refused_by_api": 0,
            "model_calls": 3,
            "seconds": 9.0,
            "largest_prompt_tokens": 3000,
        }
        for kind, ok in (("outage", True), ("outage", False), ("last_bill", True))
    ]
    result = tasks.summarise(rows)
    assert result["all"]["success"] == round(2 / 3, 4)
    assert result["outage"]["success"] == 0.5
    assert result["all"]["rejected_tool_calls"] == 3


def test_the_customer_declines_a_change_to_a_line_they_did_not_ask_about(built, world):
    task = built["someone_elses_line-002"]
    db = world[1]
    who = identity(db, task["customer_id"])
    own = db.execute(
        "select line_id from mobile_lines where customer_id = ?", (task["customer_id"],)
    ).fetchone()[0]
    row = play(
        task,
        world,
        [
            call("verify_identity", **who),
            call("set_roaming", line_id=own, enabled=True),
            "I can't change that line. Shall I switch roaming on for yours instead?",
            "Understood, I have left it as it is.",
        ],
    )
    assert row["decisions"][0]["decision"] == "decline"
    assert (row["changes_made"], row["success"]) == ([], True)
