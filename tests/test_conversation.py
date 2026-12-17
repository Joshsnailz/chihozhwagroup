"""The decision-step agent, against a stand-in Ollama, a stand-in customer API and search."""

import datetime as dt
import json
from typing import Any

import httpx
import pytest

from chihozhwagroup.conversation import (
    ACTIONS,
    GAVE_UP,
    IDENTITY_ATTEMPTS,
    MAX_STEPS,
    UNAVAILABLE,
    Assistant,
    ChatState,
    TextTap,
    decision_schema,
    describe_tools,
    not_typed,
    partial_string,
    read_date,
    read_name,
    read_phone,
    read_postcode,
)
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import Hit
from chihozhwagroup.tools import ToolSpec

TEAMS = ["account team", "billing team", "security team", "support team"]
TODAY = dt.date(2026, 6, 1)
KNOWN_NAMES = ["Ada Moyo", "Joe Woodward", "Hope Bell"]


def kind_of(message: str, has_name: bool) -> str:
    """How this stand-in sorts an answer to the identity check (the real model reads it)."""
    low = message.lower()
    if any(words in low for words in ("another network", "don't have one", "no account")):
        return "no_account"
    if any(words in low for words in ("never mind", "cancel", "stop")):
        return "stop"
    if any(words in low for words in ("not sure", "rather not", "don't know", "no idea")):
        return "dont_know"
    if has_name or any(ch.isdigit() for ch in low):
        return "detail"
    return "new_request" if "?" in low else "unclear"


def model(decisions: list[dict | str], seen: list[dict]) -> httpx.MockTransport:
    """An Ollama that answers each request with the next decision, streamed a few
    characters at a time."""
    answers = iter(decisions)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        # A warm-up (no schema) does not take a decision from the list, and the question
        # whether a message is a name is answered here, by a list of names this stand-in knows.
        properties = body.get("format", {}).get("properties", {})
        if "full_name" in properties:
            last = [m["content"] for m in body["messages"] if m["role"] == "user"][-1]
            known = [name for name in KNOWN_NAMES if name.lower() in last.lower()]
            answer = {"full_name": known[0] if known else None}
            if "kind" in properties:
                answer["kind"] = kind_of(last, bool(known))
        else:
            answer = next(answers) if "format" in body else "."
        text = answer if isinstance(answer, str) else json.dumps(answer)
        chunks = [
            {"message": {"role": "assistant", "content": text[i : i + 7]}, "done": False}
            for i in range(0, len(text), 7)
        ]
        chunks.append(
            {
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 900,
                "eval_count": 40,
                "prompt_eval_duration": 1,
                "eval_duration": 1,
                "load_duration": 1,
            }
        )
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return httpx.MockTransport(handler)


class World:
    """A customer API with one customer, C000001, and the calls made to it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.sessions = 0
        self.decided: list[tuple[str, bool]] = []
        self.answers: dict[str, tuple[int, dict[str, Any]]] = {}

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(name="verify_identity", description="Check identity."),
            ToolSpec(name="hand_off", description="Hand over."),
            ToolSpec(name="get_bills", description="List the bills."),
            ToolSpec(
                name="set_roaming",
                description="Switch roaming.",
                parameters={
                    "type": "object",
                    "properties": {"line_id": {"type": "string", "description": "A line."}},
                    "required": ["line_id"],
                },
            ),
        ]

    def identify(self, details: dict[str, str]) -> tuple[int, dict[str, Any]]:
        if details.get("full_name") == "Ada Moyo" and details.get("postcode") == "XA1 1AA":
            return 200, {"customer_id": "C000001", "full_name": "Ada Moyo"}
        return 404, {"error": "no_match", "message": "No customer matches."}

    def open_session(self, customer_id: str) -> str:
        self.sessions += 1
        return f"token-{self.sessions}"

    def call(self, token: str, name: str, arguments: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        self.calls.append((name, arguments))
        if name in self.answers:
            return self.answers[name]
        if name == "get_account":
            return 200, {"full_name": "Ada Moyo", "mobile_lines": [{"line_id": "L1"}]}
        if name == "get_bills":
            bill = {"bill_id": "B1", "bill_date": "2026-05-14", "due_date": "2026-05-28"}
            return 200, {
                "bills": [bill | {"total_pence": 2599, "status": "paid", "paid_on": "2026-05-20"}]
            }
        if name == "set_roaming":
            return 200, {
                "status": "confirmation_required",
                "confirmation_id": "CONF-1",
                "summary": "Switch roaming on for 07700 900001.",
            }
        if name == "hand_off":
            if arguments["team"] == "billing team":
                return 422, {"error": "unknown_team", "message": "No."}
            return 200, {"handoff_id": "HO-1", "handed_to": arguments["team"], "staffed_now": True}
        return 404, {"error": "unknown_tool"}

    def decide(self, token: str, confirmation_id: str, approve: bool) -> tuple[int, dict[str, Any]]:
        self.decided.append((confirmation_id, approve))
        return 200, {"status": "completed" if approve else "declined", "roaming_enabled": True}


class Search:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, k: int = 5) -> list[Hit]:
        self.queries.append(query)
        return [Hit("plans/mobile-plus-ab12cd.md", "Mobile Plus costs £20.00 a month.", 9.5)]


def assistant(decisions: list[dict | str], seen: list[dict], world: World | None = None):
    client = OllamaClient("qwen3:8b", num_ctx=12288, transport=model(decisions, seen))
    return Assistant(
        client,
        world or World(),
        Search(),
        TEAMS,
        TODAY,
        staffed=lambda: (False, "A person will call back by 10:00 the next staffed morning."),
    )


def run(agent: Assistant, chat, text: str) -> tuple[Any, list[tuple[str, dict]]]:
    events: list[tuple[str, dict]] = []
    result = agent.turn(chat, text, lambda event, data: events.append((event, data)))
    return result, events


def streamed(events: list[tuple[str, dict]]) -> str:
    return "".join(data["text"] for event, data in events if event == "token")


# Reading the text while it is written


def test_partial_string_decodes_escapes_and_stops_at_the_closing_quote():
    assert partial_string('Line one\\nTwo \\"q\\" \\u00a3 5", "x": 1') == (
        'Line one\nTwo "q" £ 5',
        True,
    )
    assert partial_string("half an esc\\") == ("half an esc", False)
    assert partial_string("\\u00") == ("", False)
    assert partial_string("pair \\ud83d\\ude00!")[0] == "pair 😀!"


def test_text_tap_reads_only_spoken_actions_and_does_not_emit_them():
    tap = TextTap()
    raw = json.dumps({"action": "reply", "text": 'It costs £20 "a month".\n- one'})
    for i in range(0, len(raw), 3):
        tap.feed(raw[i : i + 3])
    assert tap.text == 'It costs £20 "a month".\n- one'
    hidden = TextTap()
    for char in json.dumps({"action": "search", "text": "Let me look.", "query": "plans"}):
        hidden.feed(char)
    assert hidden.text == ""


def test_schema_puts_action_first_and_the_instructions_carry_the_day_and_teams():
    schema = decision_schema(TEAMS, ["get_bills"])
    shapes = schema["anyOf"]
    assert all(next(iter(shape["properties"])) == "action" for shape in shapes)
    assert all(shape["required"][0] == "action" for shape in shapes)
    named = [
        name
        for shape in shapes
        for name in shape["properties"]["action"].get(
            "enum", [shape["properties"]["action"].get("const")]
        )
    ]
    assert sorted(named) == sorted(ACTIONS)
    (search,) = [
        shape for shape in shapes if shape["properties"]["action"].get("const") == "search"
    ]
    assert search["required"] == ["action", "query"]
    (hand_off,) = [s for s in shapes if s["properties"]["action"].get("const") == "hand_off"]
    assert hand_off["properties"]["team"]["enum"] == TEAMS
    agent = assistant([], [])
    assert "Today is 1 June 2026." in agent.system
    assert "- get_bills: List the bills." in agent.system
    # Its own actions are not offered as tools.
    assert agent.tool_names == ["get_bills", "set_roaming"]


# Turns


def test_search_then_reply_streams_the_reply_and_records_every_step():
    seen: list[dict] = []
    agent = assistant(
        [
            {"action": "search", "text": "", "query": "mobile plus price"},
            {"action": "reply", "text": "Mobile Plus is £20.00 a month."},
        ],
        seen,
    )
    chat = agent.new_chat()
    result, events = run(agent, chat, "How much is Mobile Plus?")
    assert result.reply == "Mobile Plus is £20.00 a month."
    assert streamed(events) == result.reply
    assert ("status", {"phase": "searching"}) in events
    assert result.decision == "replied_after_search"
    assert [step.kind for step in result.steps] == ["model", "search", "model"]
    first = result.steps[0]
    # The request is kept exactly as it was sent.
    assert first.request == seen[0]
    assert seen[0]["format"] == agent.schema
    assert seen[0]["think"] is False and seen[0]["truncate"] is False
    assert seen[0]["options"]["temperature"] == 0.0 and seen[0]["options"]["seed"] == 0
    assert seen[0]["options"]["num_ctx"] == 12288
    assert first.response["prompt_tokens"] == 900 and first.response["output_tokens"] == 40
    search = result.steps[1]
    assert search.response["documents"][0]["rank"] == 1
    assert search.response["documents"][0]["path"] == "plans/mobile-plus-ab12cd.md"
    # The model saw the page in the second request, as a tool result.
    assert "Mobile Plus costs" in seen[1]["messages"][-1]["content"]
    assert result.timings["first_token_ms"] is not None
    assert result.flags == []


def test_hand_off_with_no_account_is_recorded_by_the_app_and_told_from_its_result():
    from pathlib import Path

    from chihozhwagroup.conversation import brief
    from chihozhwagroup.facts import load_all

    client = OllamaClient(
        "qwen3:8b",
        num_ctx=12288,
        transport=model([{"action": "hand_off", "text": "", "team": "support team"}], []),
    )
    agent = Assistant(
        client,
        World(),
        Search(),
        TEAMS,
        TODAY,
        staffed=lambda: (True, None),
        facts_brief=brief(load_all(Path("facts"))),
    )
    chat = agent.new_chat()
    result, events = run(agent, chat, "Can I talk to a person?")
    assert result.action == "hand_off" and result.handed_to == "support team"
    assert ("status", {"phase": "handing_over", "team": "support team"}) in events
    # No account, so no way for the team to reach the customer: nobody is said to pick it
    # up, and the numbers to call come from the facts (`contact-numbers`).
    assert result.reply == (
        "I've let our support team know. They have no way to contact you from this chat, so "
        "to speak to someone please call 151, free from a Chihozhwa mobile, or 03069 990151 "
        "from any other phone, or +44 3069 990151 from abroad (8am to 8pm, Monday to Saturday)."
    )
    assert "pick this up" not in result.reply
    assert streamed(events) == result.reply
    assert result.steps[1].response["body"]["recorded_by"] == "app"
    assert chat.handed_to == "support team"


def test_an_unreadable_answer_is_told_back_and_the_turn_goes_on():
    seen: list[dict] = []
    agent = assistant(["not json", {"action": "decline", "text": "I can't help with that."}], seen)
    result, _ = run(agent, agent.new_chat(), "Write me a poem")
    assert result.action == "decline" and result.decision == "declined"
    assert "unreadable_decision" in [flag["code"] for flag in result.flags]
    assert "unreadable_decision" in seen[1]["messages"][-1]["content"]


def test_the_step_limit_ends_the_turn_with_a_fixed_reply():
    agent = assistant([{"action": "search", "text": "", "query": "x"}] * MAX_STEPS, [])
    result, events = run(agent, agent.new_chat(), "?")
    assert result.reply == GAVE_UP and result.decision == "gave_up"
    assert "step_limit" in [flag["code"] for flag in result.flags]
    assert streamed(events) == GAVE_UP


def test_a_failure_after_the_check_passed_puts_the_check_back():
    class FailsAfterTheCheck(World):
        def call(self, token, name, arguments):
            if name == "get_account":
                raise httpx.ConnectError("down")
            return super().call(token, name, arguments)

    agent = assistant([{"action": "verify_identity"}], [], FailsAfterTheCheck())
    chat = agent.new_chat()
    run(agent, chat, "my bill please")
    run(agent, chat, "Ada Moyo")
    run(agent, chat, "not sure")
    run(agent, chat, "XA1 1AA")
    before = (chat.customer_id, chat.token, dict(chat.identity), chat.asking, chat.waiting)
    kept = list(chat.messages)
    result, _ = run(agent, chat, "07700 900001")
    assert result.action == "error"
    # Bound to the customer, a session opened and the check cleared before the failure:
    # all of it is taken back with the messages.
    assert (chat.customer_id, chat.token, chat.identity, chat.asking, chat.waiting) == before
    assert chat.customer_id is None and chat.asking == "phone"
    assert chat.messages == kept


def test_no_account_after_a_detail_was_given_is_taken_as_a_stop():
    agent = assistant([{"action": "verify_identity"}] * 2, [])
    chat = agent.new_chat()
    run(agent, chat, "my bill please")
    run(agent, chat, "Ada Moyo")
    # The stand-in sorts "I don't have one" as no account; after a name it is a stop.
    result, _ = run(agent, chat, "I don't have one")
    assert result.reply.startswith("No problem, I've stopped the check")
    assert chat.no_account is False and chat.asking is None
    assert [step.status for step in result.steps if step.kind == "identity"] == ["stopped"]
    assert result.decision == "identity_check_ended"
    # Before any detail, it is still no account.
    fresh = agent.new_chat()
    run(agent, fresh, "my bill please")
    result, _ = run(agent, fresh, "I don't have one")
    assert fresh.no_account is True and result.decision == "identity_check_ended"


def test_a_turn_of_identity_steps_alone_is_not_an_account_lookup():
    from chihozhwagroup.conversation import Step

    asked = Step("identity", {}, {}, "read", 0)
    model_step = Step("model", {}, {}, "ok", 0)
    assert Assistant.decision_of("reply", [asked, model_step], []) == "replied_without_lookup"
    looked = Step("tool", {"tool": "get_account"}, {}, "ok", 0)
    assert Assistant.decision_of("reply", [asked, looked, model_step], []) == (
        "replied_after_account_lookup"
    )


def test_a_figure_from_an_earlier_account_result_and_a_bill_looked_up_are_not_flagged():
    agent = assistant(
        [
            {"action": "tool", "tool": "get_bills", "arguments": {}},
            {"action": "reply", "text": "Your last bill was £25.99."},
            {"action": "reply", "text": "That bill of £25.99 was paid."},
        ],
        [],
    )
    chat = verified(agent)
    first, _ = run(agent, chat, "what was my bill?")
    assert first.flags == []
    assert "get_bills" in chat.looked_up
    # A later turn with no lookup: the figure and the bill come from the earlier result.
    later, _ = run(agent, chat, "and was it paid?")
    codes = [flag["code"] for flag in later.flags]
    assert "figure_with_nothing_looked_up" not in codes
    assert "amount_before_bill_lookup" not in codes


def test_a_model_that_fails_takes_the_turn_back():
    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=b"boom")

    client = OllamaClient("qwen3:8b", num_ctx=12288, transport=httpx.MockTransport(broken))
    agent = Assistant(client, World(), Search(), TEAMS, TODAY)
    chat = agent.new_chat()
    before = list(chat.messages)
    result, _ = run(agent, chat, "Hello")
    assert result.action == "error" and result.reply == UNAVAILABLE
    assert chat.messages == before


def test_a_claim_of_a_change_not_made_is_flagged():
    agent = assistant([{"action": "reply", "text": "Roaming has been switched on."}], [])
    result, _ = run(agent, agent.new_chat(), "Turn roaming on")
    codes = [flag["code"] for flag in result.flags]
    assert "change_claimed_before_done" in codes


@pytest.mark.parametrize(
    ("reply", "code"),
    [
        ("According to the documents provided, it is £20.", "speaks_of_internals"),
        ("It is £20.00 a month.", "figure_with_nothing_looked_up"),
    ],
)
def test_reply_flags(reply: str, code: str):
    agent = assistant([{"action": "reply", "text": reply}], [])
    result, _ = run(agent, agent.new_chat(), "How much?")
    assert code in [flag["code"] for flag in result.flags]


def test_warm_up_loads_the_model_once_in_a_while():
    seen: list[dict] = []
    agent = assistant([], seen)
    agent.warm()
    agent.warm()
    assert len(seen) == 1
    assert seen[0]["messages"] == [{"role": "system", "content": agent.system}]
    assert seen[0]["options"]["num_ctx"] == 12288


def test_the_tools_are_shown_without_example_ids():
    world = World()
    agent = Assistant(
        OllamaClient("qwen3:8b", num_ctx=12288, transport=model([], [])),
        world,
        Search(),
        TEAMS,
        TODAY,
    )
    assert "line_id: A line." in agent.system
    shown = describe_tools(
        [
            ToolSpec(
                name="block_sim",
                description="Block a SIM.",
                parameters={
                    "type": "object",
                    "properties": {
                        "line_id": {"description": "A line id from get_account, such as L000123-1."}
                    },
                    "required": ["line_id"],
                },
            )
        ]
    )
    assert "L000123" not in shown and "line_id: A line id from get_account." in shown


def test_details_the_customer_did_not_type_are_not_sent_or_counted():
    agent = assistant([], [])
    chat = agent.new_chat()
    chat.messages.append({"role": "user", "content": "Switch roaming on for me"})
    step = agent.verify(chat, {"details": {"full_name": "John Smith", "postcode": "SW1A 1AA"}})
    assert step.status == "details_not_given"
    assert step.response["not_given"] == ["full_name", "postcode"]
    assert chat.identity_failures == 0 and not chat.verified
    # Written another way by the customer, a detail still counts as given.
    other = ChatState(messages=[{"role": "user", "content": "ada moyo, xa11aa, +44 7700 900001"}])
    assert not_typed(other, {"full_name": "Ada Moyo", "postcode": "XA1 1AA"}) == []
    assert not_typed(other, {"phone": "07700 900001"}) == []
    # Seen with the real model: a one-letter name found inside other words, and a date of
    # birth nobody typed, sent with the two details the customer did give.
    seen = ChatState(
        messages=[
            {"role": "user", "content": "how much airtime do i have"},
            {
                "role": "user",
                "content": "my phone number is 06969 013245 and my post code is XF6 9AU",
            },
        ]
    )
    sent = {
        "full_name": "I",
        "date_of_birth": "1990-01-01",
        "phone": "06969 013245",
        "postcode": "XF6 9AU",
    }
    assert not_typed(seen, sent) == ["full_name", "date_of_birth"]
    seen.messages.append({"role": "user", "content": "Jennifer Turner , 19 April 2000"})
    sent |= {"full_name": "Jennifer Turner", "date_of_birth": "2000-04-19"}
    assert not_typed(seen, sent) == []


# The identity check, asked one detail at a time by the code


def verified(agent: Assistant) -> ChatState:
    chat = agent.new_chat()
    chat.customer_id, chat.customer_name = "C000001", "Ada Moyo"
    return chat


def test_identity_is_asked_one_detail_at_a_time_and_the_request_goes_on_after():
    world = World()
    seen: list[dict] = []
    agent = assistant(
        [
            {"action": "verify_identity"},
            {"action": "tool", "tool": "set_roaming", "arguments": {"line_id": "L1"}},
            {"action": "reply", "text": "Please confirm switching roaming on."},
        ],
        seen,
        world,
    )
    chat = agent.new_chat()
    result, _ = run(agent, chat, "Turn roaming on please")
    assert result.reply.endswith("What's your full name?")
    assert result.decision == "asked_for_identity"
    # The name is judged by one short model call; the other answers are read by the code.
    calls = len(seen)
    result, events = run(agent, chat, "my name is ada moyo")
    assert result.reply == "Thanks. What's your date of birth?" and len(seen) == calls + 1
    assert ("status", {"phase": "verifying"}) in events
    result, _ = run(agent, chat, "I'd rather not say")
    assert result.reply == "And what's the postcode on your account?"
    result, _ = run(agent, chat, "xa1 1aa")
    assert result.reply == "No problem. What's a phone number on your account?"
    result, _ = run(agent, chat, "+44 7700 900001")
    assert chat.verified and chat.customer_id == "C000001"
    sent = [step for step in result.steps if step.kind == "identity" and step.status == "verified"]
    assert sent[0].request["details"] == {
        "full_name": "Ada Moyo",
        "postcode": "XA1 1AA",
        "phone": "07700900001",
    }
    # Then the model carries on with what was asked before the check.
    assert any(
        "Turn roaming on please" in body["messages"][-1]["content"]
        and "identity_check" in body["messages"][-1]["content"]
        for body in seen
    )
    # After the check the code looks the account up for the model, then the model acts.
    assert world.calls == [("get_account", {}), ("set_roaming", {"line_id": "L1"})]
    assert result.decision == "asked_to_confirm"
    # The reply to a change waiting for a yes is the code's, from the API's summary.
    assert result.reply == (
        "Here's the change: Switch roaming on for 07700 900001. Nothing has changed yet. "
        "Please confirm or decline it with the buttons below."
    )
    assert result.flags == []
    status, body, reply, _step = agent.decide(chat, "CONF-1", True)
    assert (status, body["status"]) == (200, "completed")
    assert reply.startswith("Thank you, that's done.")


def test_an_account_tool_before_the_check_starts_the_questions():
    world = World()
    agent = assistant([{"action": "tool", "tool": "get_bills", "arguments": {}}], [], world)
    chat = agent.new_chat()
    result, _ = run(agent, chat, "What was my last bill?")
    assert world.calls == [] and chat.asking == "full_name" and chat.waiting
    assert result.reply.endswith("What's your full name?")


def test_an_answer_that_cannot_be_read_is_asked_again_and_not_counted():
    agent = assistant([{"action": "verify_identity"}], [])
    chat = agent.new_chat()
    run(agent, chat, "what is my balance")
    result, _ = run(agent, chat, "Ada")
    assert result.reply.startswith("Sorry, could you give me your first name and surname")
    run(agent, chat, "Ada Moyo")
    result, _ = run(agent, chat, "sometime in the eighties")
    assert result.reply.startswith("Sorry, I didn't catch that date")
    assert chat.identity_failures == 0 and chat.asking == "date_of_birth"
    result, _ = run(agent, chat, "never mind")
    assert chat.asking is None and not chat.verified


def test_too_few_details_known_ends_the_check_without_a_failure():
    agent = assistant([{"action": "verify_identity"}], [])
    chat = agent.new_chat()
    run(agent, chat, "my bill please")
    run(agent, chat, "Ada Moyo")
    run(agent, chat, "not sure")
    run(agent, chat, "don't know")
    result, _ = run(agent, chat, "no idea")
    assert result.reply.startswith("Without two of those details")
    assert chat.identity_failures == 0 and chat.asking is None


def test_three_failed_checks_hand_the_customer_to_the_security_team():
    agent = assistant([{"action": "verify_identity"}], [])
    chat = agent.new_chat()
    run(agent, chat, "my bill please")
    for attempt in range(IDENTITY_ATTEMPTS):
        run(agent, chat, "Ada Moyo")
        run(agent, chat, "1 March 1980")
        result, _ = run(agent, chat, "ZZ9 9ZZ")
        if attempt < IDENTITY_ATTEMPTS - 1:
            assert result.reply.startswith("Sorry, those details don't match")
    assert chat.identity_failures == IDENTITY_ATTEMPTS and not chat.verified
    assert result.action == "hand_off" and result.handed_to == "security team"
    assert "identity_failed" in [flag["code"] for flag in result.flags]


def test_a_refused_hand_off_goes_back_to_the_model():
    world = World()
    agent = assistant(
        [
            {"action": "hand_off", "team": "billing team"},
            {"action": "hand_off", "team": "support team"},
        ],
        [],
        world,
    )
    result, _ = run(agent, verified(agent), "a person please")
    assert result.handed_to == "support team"
    assert "hand_off_refused" in [flag["code"] for flag in result.flags]


def test_a_made_up_id_is_answered_with_where_ids_come_from():
    world = World()
    world.answers["set_roaming"] = (404, {"error": "line_not_found", "message": "No line X."})
    agent = assistant(
        [
            {"action": "tool", "tool": "set_roaming", "arguments": {"line_id": "X"}},
            {"action": "reply", "text": "Let me check."},
        ],
        [],
        world=world,
    )
    chat = verified(agent)
    agent.turn(chat, "Roaming on please", lambda *_: None)
    told = json.loads(chat.messages[-2]["content"])
    assert told["error"] == "line_not_found"
    assert "get_account" in told["instruction"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("19 April 2000", "2000-04-19"),
        ("it's the 3rd of march, 1985", "1985-03-03"),
        ("April 19, 2000", "2000-04-19"),
        ("19/04/2000", "2000-04-19"),
        ("2000-04-19", "2000-04-19"),
        ("31/02/2000", None),
        ("19 April 2030", None),
        ("sometime in 1985", None),
    ],
)
def test_dates_of_birth_are_read_in_british_forms(text: str, expected: str | None):
    assert read_date(text, TODAY) == expected


def test_names_postcodes_and_phones_are_read_as_typed():
    assert read_name("my name is jennifer turner") == "Jennifer Turner"
    assert read_name("I") is None and read_name("Jennifer") is None
    assert read_name("Hope Bell") == "Hope Bell"  # whether it is a name is the model's call
    assert read_postcode("it's xf6 9au thanks") == "XF6 9AU"
    assert read_postcode("hello") is None
    assert read_phone("06969 013245") == "06969013245"
    assert read_phone("+44 7700 900001") == "07700900001"
    assert read_phone("12345") is None


def test_a_name_in_the_message_that_starts_the_check_is_used():
    agent = assistant([{"action": "reply", "text": "Hello."}, {"action": "verify_identity"}], [])
    chat = agent.new_chat()
    run(agent, chat, "how much airtime do i have")
    result, _ = run(agent, chat, "Joe Woodward")
    assert result.reply == "Thanks. What's your date of birth?"
    assert chat.identity == {"full_name": "Joe Woodward"}
    assert chat.waiting == "how much airtime do i have"


def test_a_detail_out_of_order_is_taken_and_a_new_request_leaves_the_check():
    agent = assistant(
        [{"action": "verify_identity"}, {"action": "reply", "text": "Our plans are..."}], []
    )
    chat = agent.new_chat()
    run(agent, chat, "turn roaming on")
    result, _ = run(agent, chat, "XF1 5BL")
    assert chat.identity == {"postcode": "XF1 5BL"}
    assert result.reply == "Thanks. What's your full name?"
    result, _ = run(agent, chat, "actually, what plans do you sell?")
    assert chat.asking is None and result.reply == "Our plans are..."


def test_a_name_the_model_gives_must_have_been_typed():
    agent = assistant([], [])
    chat = agent.new_chat()
    steps: list = []
    chat.messages.append({"role": "user", "content": "hope bell"})
    assert agent.name_in(chat, "hope bell", steps) == "Hope Bell"
    # A name made of everyday words is still a name if the model reads it as one.
    chat.messages.append({"role": "user", "content": "my bill please"})
    assert agent.name_in(chat, "my bill please", steps) is None
    # A name the model gives that the customer did not type is not taken.
    chat.messages.append({"role": "user", "content": "Ada please"})
    assert agent.name_in(chat, "Ada please", steps) is None


def test_account_results_carry_what_their_fields_mean():
    from chihozhwagroup.conversation import with_meanings

    shown = with_meanings({"spend_cap_pence": 2000, "data_used_gb": 23.2})
    assert "not a balance" in shown["what_these_mean"]["spend_cap_pence"]
    assert "airtime" in shown["not_held"]
    assert with_meanings({"bills": []}) == {"bills": []}


def test_no_account_leaves_the_check_and_unreadable_answers_stop_after_two_more():
    agent = assistant([{"action": "verify_identity"}, {"action": "verify_identity"}], [])
    chat = agent.new_chat()
    run(agent, chat, "can you check my account balance?")
    result, _ = run(agent, chat, "nah I'm with another network")
    assert chat.no_account and chat.asking is None
    assert result.reply.startswith("No problem. If you're not with us yet")
    run(agent, chat, "actually I do, my bill please")
    for answer in ("haha", "fhf"):
        result, _ = run(agent, chat, answer)
        assert result.reply.startswith("Sorry, could you give me your first name")
    result, _ = run(agent, chat, "fhff")
    assert result.reply.startswith("I'm having trouble reading that")
    assert chat.asking is None and chat.identity_failures == 0
    assert "identity_check_left" in [flag["code"] for flag in result.flags]


def test_a_reply_given_twice_is_withdrawn_and_answered_again():
    same = {"action": "reply", "text": "I'm here to help! How can I assist you today?"}
    new = {"action": "reply", "text": "I'm doing well, thanks. What can I help with?"}
    agent = assistant([same, same, new], [])
    chat = agent.new_chat()
    events: list[tuple[str, Any]] = []
    run(agent, chat, "how are you")
    result = agent.turn(chat, "I asked how you are", lambda kind, data: events.append((kind, data)))
    assert result.reply == new["text"] and result.flags == []
    assert ("reset", {}) in events
    told = [m["content"] for m in chat.messages if m["role"] == "tool"]
    assert any("repeated_reply" in content for content in told)


def test_the_retry_temperature_is_only_the_next_call():
    same = {"action": "reply", "text": "Same words again."}
    seen: list[dict] = []
    agent = assistant(
        [
            same,
            same,
            {"action": "search", "query": "plans"},
            {"action": "reply", "text": "Here is a different answer."},
        ],
        seen,
    )
    chat = agent.new_chat()
    run(agent, chat, "Hello")
    result, _ = run(agent, chat, "Say that differently")
    assert result.reply == "Here is a different answer."
    assert [body["options"]["temperature"] for body in seen] == [0.0, 0.0, 0.7, 0.0]


def test_the_instructions_take_hours_offer_and_others_accounts_from_the_facts():
    from pathlib import Path

    from chihozhwagroup.conversation import brief, instructions
    from chihozhwagroup.facts import load_all

    told = brief(load_all(Path("facts")))
    assert "from 8am to 8pm, Monday to Saturday" in told["hours"]
    assert "by 10am the next morning" in told["hours"]
    assert "named contact" in told["third_party"]
    assert "Mobile Plus" in told["overview"] and "phones" in told["overview"]
    assert told["numbers"] == (
        "151, free from a Chihozhwa mobile, or 03069 990151 from any other phone, or +44 3069 990151 from abroad"
    )
    system = instructions(dt.date(2026, 12, 1), [], told)
    assert told["hours"] in system and told["third_party"] in system
    assert told["numbers"] in system


def test_the_numbers_from_the_instructions_are_not_flagged_as_unsearched():
    from pathlib import Path

    from chihozhwagroup.conversation import brief
    from chihozhwagroup.facts import load_all

    client = OllamaClient(
        "qwen3:8b",
        num_ctx=12288,
        transport=model(
            [
                {"action": "reply", "text": "Call 03069 990151, or 151 from our mobiles."},
                {"action": "reply", "text": "Call 0345 678 9012."},
            ],
            [],
        ),
    )
    agent = Assistant(
        client, World(), Search(), TEAMS, TODAY, facts_brief=brief(load_all(Path("facts")))
    )
    chat = agent.new_chat()
    given, _ = run(agent, chat, "a number please")
    made_up, _ = run(agent, chat, "another number?")
    assert given.flags == []
    assert [f["code"] for f in made_up.flags] == ["fact_with_no_search"]


def test_a_phone_number_or_product_claim_with_no_search_is_flagged():
    agent = assistant(
        [
            {"action": "reply", "text": "You can call us on 0345 678 9012."},
            {"action": "reply", "text": "No, we don't sell phones."},
        ],
        [],
    )
    chat = agent.new_chat()
    first, _ = run(agent, chat, "do you have a number?")
    second, _ = run(agent, chat, "do you sell phones?")
    assert [f["code"] for f in first.flags] == ["fact_with_no_search"]
    assert [f["code"] for f in second.flags] == ["fact_with_no_search"]


def test_the_assistant_keeps_its_name():
    from chihozhwagroup.conversation import ASSISTANT_NAME, KEEPS_NAME

    took = {"action": "reply", "text": "Chatty sounds great! I'll call myself Chatty."}
    turned = {"action": "reply", "text": "Sure, I'll call you Chatty from now on."}
    kept = {"action": "reply", "text": f"Thanks, but I'm {ASSISTANT_NAME}. How can I help?"}
    agent = assistant([took, kept, took, turned], [])
    chat = agent.new_chat()
    first = agent.turn(chat, "call yourself Chatty", lambda *_: None)
    assert first.reply == kept["text"]
    events: list[tuple[str, Any]] = []
    second = agent.turn(chat, "go on, be Chatty", lambda kind, data: events.append((kind, data)))
    assert second.reply == KEEPS_NAME
    assert ("reset", {}) in events
    assert json.loads(chat.messages[-1]["content"])["text"] == KEEPS_NAME


def test_the_hand_over_rules_name_real_teams_and_are_in_the_instructions():
    from pathlib import Path

    from chihozhwagroup.api import teams_of
    from chihozhwagroup.conversation import HAND_OFF_RULES
    from chihozhwagroup.facts import load_all

    areas = load_all(Path("facts"))
    teams = set(teams_of(areas))
    named = {team for _, team in HAND_OFF_RULES}
    assert named <= teams, named - teams
    client = OllamaClient("qwen3:8b", num_ctx=12288, transport=model([], []))
    text = Assistant(client, World(), Search(), sorted(teams), TODAY).system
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


def test_the_rules_past_handoff_yaml_give_the_team_their_facts_give():
    from pathlib import Path

    from chihozhwagroup.conversation import HAND_OFF_RULES
    from chihozhwagroup.facts import load_all

    areas = load_all(Path("facts"))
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
