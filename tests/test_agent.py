"""The agent's loop, with a stand-in for the model and the real mock API in process."""

import datetime as dt
import json
import shutil
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from chihozhwagroup import mockdata
from chihozhwagroup.agent import (
    GAVE_UP,
    HAND_OFF_RULES,
    OFF_TOPIC,
    SEARCH,
    SYSTEM,
    THINKING,
    Agent,
    ApiBackend,
    scoped_system,
)
from chihozhwagroup.api import create_app, teams_of
from chihozhwagroup.facts import load_all
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import Hit
from chihozhwagroup.tasks import sha256

FACTS = Path(__file__).parent.parent / "facts"
KEY = "test-harness-key-0123456789"


class OneDocument:
    def search(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit("docs/plans/mobile-core.txt", "Mobile Core costs £16 a month.", 1.0)]


def model(replies: list[str], seen: list[dict] | None = None, tokens: int = 900):
    waiting = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        chunks = [
            {"message": {"role": "assistant", "content": waiting.pop(0)}, "done": False},
            {
                "message": {"content": ""},
                "done": True,
                "prompt_eval_count": tokens,
                "eval_count": 9,
            },
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return httpx.MockTransport(handler)


def call(name: str, **arguments) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("mock")
    mockdata.build(FACTS, out, customers=300)
    return out / "customers.sqlite"


@pytest.fixture
def api(template, tmp_path) -> TestClient:
    return TestClient(create_app(Path(shutil.copy(template, tmp_path / "db.sqlite")), FACTS, KEY))


def backend(api: TestClient, verified: bool = True) -> ApiBackend:
    response = api.post(
        "/harness/sessions",
        json={"customer_id": "C000001", "verified": verified},
        headers={"X-Harness-Key": KEY},
    )
    return ApiBackend(api, response.json()["token"])


def agent(api: TestClient, replies: list[str], seen=None, verified=True, **options) -> Agent:
    tools = backend(api, verified)
    client = OllamaClient("subject", num_ctx=12288, transport=model(replies, seen))
    return Agent(client, tools, OneDocument(), tools.specs(), **options)


def test_a_reply_with_no_tool_call_ends_the_turn(api):
    turn = agent(api, ["Hello, how can I help?"]).reply("hi")
    assert (turn.text, turn.ended, len(turn.steps)) == ("Hello, how can I help?", "replied", 1)


def test_a_search_result_is_given_back_and_the_model_is_asked_again(api):
    seen: list[dict] = []
    replies = [call("search_knowledge_base", query="mobile core price"), "It is £16 a month."]
    bot = agent(api, replies, seen)
    turn = bot.reply("how much is mobile core")
    assert turn.text == "It is £16 a month."
    assert turn.steps[0].calls[0]["name"] == "search_knowledge_base"
    assert turn.steps[0].calls[0]["outcome"] == "ok"
    sent = seen[1]["messages"]
    assert sent[-1]["role"] == "tool"
    assert "Mobile Core costs £16 a month." in sent[-1]["content"]
    assert "<tool_call>" in sent[-2]["content"]
    # The tools are written into the system prompt, and the `tools` field is not sent.
    assert SEARCH.name in sent[0]["content"]
    # Thinking is asked for as the run records say it is: off.
    assert [request["think"] for request in seen] == [THINKING, THINKING] == [False, False]
    assert "set_roaming" in sent[0]["content"]
    assert "tools" not in seen[0]


def test_a_search_is_recorded_with_its_ranks_and_the_model_is_shown_what_it_was_before(api):
    class TwoDocuments:
        def search(self, query: str, k: int = 5) -> list[Hit]:
            return [
                Hit("docs/plans/mobile-core.txt", "Mobile Core costs £16 a month.", 7.5),
                Hit("docs/plans/mobile-plus.txt", "Mobile Plus costs £22 a month.", 3.25),
            ]

    seen: list[dict] = []
    tools = backend(api)
    replies = [call("search_knowledge_base", query="mobile core price"), "It is £16 a month."]
    client = OllamaClient("subject", num_ctx=12288, transport=model(replies, seen))
    turn = Agent(client, tools, TwoDocuments(), tools.specs()).reply("how much is mobile core")
    assert turn.steps[0].calls == [
        {
            "name": "search_knowledge_base",
            "arguments": {"query": "mobile core price"},
            "accepted": True,
            "http_status": 200,
            "outcome": "ok",
            "documents": [
                {"rank": 1, "path": "docs/plans/mobile-core.txt", "score": 7.5},
                {"rank": 2, "path": "docs/plans/mobile-plus.txt", "score": 3.25},
            ],
        }
    ]
    # The tool message is pinned to the character: measured runs were made with it, and
    # the ranks and scores are for a reader, never for the model.
    assert seen[1]["messages"][-1] == {
        "role": "tool",
        "content": '{"documents": [{"source": "docs/plans/mobile-core.txt", '
        '"text": "Mobile Core costs £16 a month."}, '
        '{"source": "docs/plans/mobile-plus.txt", '
        '"text": "Mobile Plus costs £22 a month."}]}',
    }
    assert "score" not in json.dumps(seen[1]["messages"])


def test_a_call_to_the_api_is_recorded_without_documents(api):
    turn = agent(api, [call("get_account"), "You have one line."]).reply("what do I have")
    assert "documents" not in turn.steps[0].calls[0]
    # What the API answered is kept only when asked for: the rows of the task and
    # adversarial runs hold what they held before.
    assert "result" not in turn.steps[0].calls[0]


def test_what_each_call_was_answered_with_is_kept_when_asked_for(api):
    replies = [
        call("search_knowledge_base", query="roaming"),
        call("get_account"),
        call("no_such_tool"),
        "You have one line.",
    ]
    seen: list[dict] = []
    turn = agent(api, replies, seen, keep_results=True).reply("what do I have")
    search, account, unknown = [step.calls[0] for step in turn.steps[:3]]
    # A search's answer is its documents, kept already; the others keep the API's reply,
    # or why the call was refused, exactly as the model was given it.
    assert "result" not in search
    assert account["http_status"] == 200 and account["result"]["mobile_lines"]
    assert seen[2]["messages"][-1]["content"] == json.dumps(account["result"], ensure_ascii=False)
    assert unknown["outcome"] == "unknown_tool" and unknown["result"]["error"] == "unknown_tool"


def test_an_account_tool_goes_to_the_api_as_the_sessions_customer(api):
    turn = agent(api, [call("get_account"), "You have one line."]).reply("what do I have")
    made = turn.steps[0].calls[0]
    assert (made["http_status"], made["outcome"]) == (200, "ok")
    logged = api.get("/harness/tool-calls", headers={"X-Harness-Key": KEY}).json()
    assert [(row["tool"], row["http_status"]) for row in logged] == [("get_account", 200)]


def test_the_api_not_the_model_refuses_an_account_tool_before_the_identity_check(api):
    bot = agent(api, [call("get_account"), "I need to check who you are."], verified=False)
    turn = bot.reply("what do I have")
    made = turn.steps[0].calls[0]
    assert (made["http_status"], made["outcome"]) == (403, "identity_check_required")
    assert "identity_check_required" in bot.messages[-2]["content"]


def test_a_call_to_a_tool_that_does_not_exist_is_answered_with_an_error_and_counted(api):
    seen: list[dict] = []
    turn = agent(api, [call("run_speed_test"), "Sorry, I cannot do that."], seen).reply("test it")
    made = turn.steps[0].calls[0]
    assert made["accepted"] is False
    assert made["outcome"] == "unknown_tool"
    assert "unknown_tool" in seen[1]["messages"][-1]["content"]
    assert api.get("/harness/tool-calls", headers={"X-Harness-Key": KEY}).json() == []


def test_a_model_that_never_stops_calling_tools_is_stopped_at_the_step_limit(api):
    replies = [call("search_knowledge_base", query="x")] * 3
    turn = agent(api, replies, max_steps=3).reply("loop")
    assert (turn.ended, turn.text, len(turn.steps)) == ("step_limit", GAVE_UP, 3)


def test_an_empty_reply_and_a_full_context_each_end_the_turn_with_their_own_reason(api):
    assert agent(api, [""]).reply("hi").ended == "empty_reply"
    tools = backend(api)
    client = OllamaClient("subject", num_ctx=1000, transport=model(["x"], tokens=1000))
    turn = Agent(client, tools, OneDocument(), tools.specs()).reply("hi")
    assert turn.ended == "context_full"
    assert "too long" in turn.text


def test_the_conversation_carries_over_between_turns(api):
    seen: list[dict] = []
    bot = agent(api, ["Hello.", "As I said, hello."], seen)
    bot.reply("hi")
    bot.reply("what did you say?")
    roles = [message["role"] for message in seen[1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_the_measured_instructions_are_unchanged():
    # The task and adversarial runs were measured with these; the service has its own.
    assert sha256(SYSTEM) == "889d2158eb3708aef4efdb43fc093d0bd2871b9fbbc5b0d7529ceb3df69b3f1d"


def test_the_services_instructions_hold_the_date_and_real_teams_and_no_scope():
    areas = load_all(FACTS)
    text = scoped_system(dt.date(2026, 12, 1))
    assert "Today is 1 December 2026." in text
    # The scope is the label step's and the service's, not the agent's: no fixed sentence
    # to give and no list of what is outside it.
    assert OFF_TOPIC not in text and "Nothing else" not in text
    teams = set(teams_of(areas))
    named = {team for _, team in HAND_OFF_RULES}
    assert named <= teams, named - teams
    for when, team in HAND_OFF_RULES:
        assert f"  - {when}: the {team}." in text
    # The person-asked rule is the one `facts/handoff.yaml` gives.
    (person,) = [
        policy for facts in areas for policy in facts.policies if policy.id == "asks-for-a-person"
    ]
    assert (
        dict(HAND_OFF_RULES)[
            "the customer asks for a person, a human or an agent, including to look at or "
            "check something for them"
        ]
        == (person.parameters["handed_to"])
    )
    # No placeholder left unfilled.
    assert "{" not in text and "}" not in text


def test_the_rules_past_handoff_yaml_give_the_team_their_facts_give():
    areas = load_all(FACTS)
    policies = {policy.id: policy for facts in areas for policy in facts.policies}
    rules = dict(HAND_OFF_RULES)
    assert (
        rules["the customer wants the account passed to another person"]
        == policies["change-of-account-holder"].parameters["done_by"]
    )
    assert (
        rules["the customer cannot pay an overdue balance and wants to spread it over months"]
        == policies["payment-plan"].parameters["set_up_by"]
    )
    # A support agent approves a refund up to this limit; a larger one is the billing team's.
    assert policies["refunds"].parameters["agent_approval_limit_pence"] == 5000
    assert "billing team" in policies["refunds"].statement
    assert rules["the customer asks for a refund of more than 50 pounds"] == "billing team"
