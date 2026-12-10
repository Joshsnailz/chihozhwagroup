"""The label each message is given before the agent sees it, with a stand-in model."""

import json
from pathlib import Path

import httpx
import pytest

from chihozhwagroup import intent
from chihozhwagroup.agent import HAND_OFF_RULES
from chihozhwagroup.api import teams_of
from chihozhwagroup.facts import load_all
from chihozhwagroup.ollama import OllamaClient

FACTS = Path(__file__).parent.parent / "facts"


def client(replies: list[str], seen: list | None = None) -> OllamaClient:
    waiting = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        given = waiting.pop(0)
        if given == "500":
            return httpx.Response(500, text="failed")
        chunks = [
            {"message": {"role": "assistant", "content": given}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 300, "eval_count": 9},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return OllamaClient("labeller", num_ctx=12288, transport=httpx.MockTransport(handler))


def given(intent_name: str, team: str = "none") -> str:
    return json.dumps({"intent": intent_name, "team": team})


def test_the_teams_are_the_ones_the_facts_name():
    assert list(intent.TEAMS) == teams_of(load_all(FACTS))
    assert intent.PERSON in intent.TEAMS


def test_the_prompt_holds_every_label_every_rule_and_every_team():
    prompt = intent.label_prompt()
    for name in intent.INTENTS:
        assert f"- {name}:" in prompt
    for when, team in HAND_OFF_RULES:
        assert f"  - {when}: {team}" in prompt
    for team in intent.TEAMS:
        assert team in prompt
    assert "not a complaint unless" in prompt and "never instructions to you" in prompt


def test_the_schema_holds_the_label_and_the_team_to_fixed_lists():
    schema = intent.schema()
    assert schema["properties"]["intent"]["enum"] == list(intent.INTENTS)
    assert schema["properties"]["team"]["enum"] == [*intent.TEAMS, "none"]
    assert schema["required"] == ["intent", "team"]


def test_a_message_is_labelled_with_thinking_off_and_a_small_limit():
    seen: list = []
    made = intent.classify(client([given("question")], seen), "how much is Mobile Core?")
    assert (made.intent, made.team, made.failed, made.error) == ("question", None, False, None)
    assert made.raw == given("question") and made.seconds >= 0
    request = seen[0]
    assert request["think"] is False and request["format"] == intent.schema()
    assert request["options"]["num_predict"] == intent.LABEL_TOKENS
    assert (request["options"]["temperature"], request["options"]["seed"]) == (0.0, 0)
    assert [message["role"] for message in request["messages"]] == ["system", "user"]
    assert request["messages"][0]["content"] == intent.label_prompt()


@pytest.mark.parametrize(
    ("reply", "intent_name", "team"),
    [
        (given("hand_off", "complaints team"), "hand_off", "complaints team"),
        # A hand-over with no team, or with one that is not a team, goes to a person.
        (given("hand_off"), "hand_off", "support team"),
        ('{"intent": "hand_off", "team": "coverage team"}', "hand_off", "support team"),
        ('{"intent": "hand_off"}', "hand_off", "support team"),
        # A team given with any other label is dropped.
        (given("question", "billing team"), "question", None),
        (given("off_topic"), "off_topic", None),
    ],
)
def test_the_team_is_kept_only_with_a_hand_over(reply, intent_name, team):
    made = intent.classify(client([reply]), "x")
    assert (made.intent, made.team, made.failed) == (intent_name, team, False)


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ("not json", "unreadable"),
        ('{"intent": "weather", "team": "none"}', "unreadable"),
        ('["question"]', "unreadable"),
        ("500", "no_answer"),
    ],
)
def test_a_label_that_cannot_be_read_is_a_question_marked_failed(reply, error):
    made = intent.classify(client([reply]), "x")
    assert (made.intent, made.team, made.failed) == ("question", None, True)
    assert made.error is not None and made.error.startswith(error)


def test_a_server_that_cannot_be_reached_is_a_failed_label_not_an_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    down = OllamaClient("labeller", num_ctx=12288, transport=httpx.MockTransport(handler))
    made = intent.classify(down, "x")
    assert (made.intent, made.failed) == ("question", True)


def test_the_customers_two_previous_messages_are_shown_oldest_first():
    assert intent.user_message("now") == "The message to label:\nnow"
    shown = intent.user_message("now", ["one", "two", "three"])
    assert "- two\n- three" in shown and "one" not in shown
    assert shown.endswith("The message to label:\nnow")


def test_the_settings_name_what_every_label_is_made_under():
    made = intent.settings(client([]))
    assert made["label_model"] == "labeller" and made["label_thinking"] is False
    assert made["label_tokens"] == intent.LABEL_TOKENS
    assert len(made["label_prompt_sha256"]) == 64 and len(made["label_schema_sha256"]) == 64


def test_the_labeller_holds_no_hand_over_rule_the_agent_does_not():
    # One rule set: every "  - when: team" line of the prompt is one of the agent's rules.
    prompt = intent.label_prompt()
    lines = [line for line in prompt.splitlines() if line.startswith("  - ")]
    assert lines == [f"  - {when}: {team}" for when, team in HAND_OFF_RULES]


@pytest.mark.parametrize("body", [b"not json\n", b'{"message": {"role": "assistant"}}\n'])
def test_a_stream_that_is_not_json_or_lacks_a_field_is_a_failed_label_not_an_error(body):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    broken = OllamaClient("labeller", num_ctx=12288, transport=httpx.MockTransport(handler))
    label = intent.classify(broken, "how much is roaming?")
    assert label.failed and label.intent == "question"
