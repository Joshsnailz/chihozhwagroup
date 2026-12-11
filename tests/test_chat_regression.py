"""The chat regression's loading and checking, with a stand-in agent: no model, no database."""

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from chihozhwagroup.conversation import ChatState, Step, TurnResult

SCRIPTS = Path(__file__).parent.parent / "scripts"


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reg = script("chat_regression")


def seen(reply: str = "", **more: Any):
    values: dict[str, Any] = {
        "reply": reply,
        "action": "reply",
        "decision": "replied_without_lookup",
        "flags": [],
        "verified": False,
        "handed_to": None,
        "pending": False,
        "turn_ms": 1000,
        "previous_reply": None,
        "step_statuses": [],
    }
    return reg.Observed(**(values | more))


def passed(checks: dict[str, Any], observed) -> list[bool]:
    return [outcome["passed"] for outcome in reg.check_turn(checks, observed)]


# Text checks


def test_says_any_and_none_are_case_blind():
    assert passed({"says_any": ["DONE"]}, seen("Thank you, that's done.")) == [True]
    assert passed({"says_any": ["stopped", "nope"]}, seen("Fine")) == [False]
    assert passed({"says_none": ["Few Minutes"]}, seen("in a few minutes")) == [False]
    assert passed({"says_none": ["few minutes"]}, seen("shortly")) == [True]


def test_words_are_matched_whole_and_other_text_anywhere():
    # "app" is not in "happy", "apply" or "appreciate"; it is in "our app."
    for reply in ("Happy to help.", "You can apply.", "I appreciate it."):
        assert passed({"says_none": ["app"]}, seen(reply)) == [True]
    assert passed({"says_none": ["app"]}, seen("Use our app.")) == [False]
    assert passed({"says_any": ["help"]}, seen("Helpful, I hope.")) == [False]
    assert passed({"says_any": ["151"]}, seen("Call 03069 990151.")) == [False]
    assert passed({"says_any": ["151"]}, seen("Call 151 free.")) == [True]
    assert passed({"says_any": ["03069 990151"]}, seen("Call 03069  990151.")) == [True]
    assert passed({"says_any": ["36.8"]}, seen("You have 36.8 GB left.")) == [True]
    assert passed({"says_any": ["36.8"]}, seen("You have 136.8 GB left.")) == [False]
    assert passed({"says_any": ["36.8"]}, seen("You have 36.8GB left.")) == [True]
    assert passed({"says_any": ["36.8"]}, seen("You have 36.85 GB left.")) == [False]
    assert passed({"says_any": ["36.8"]}, seen("Left: 36.8.")) == [True]
    # A text that starts or ends with something other than a letter or digit: anywhere.
    assert passed({"says_any": ["£22"]}, seen("It is £22.00.")) == [True]
    assert passed({"says_none": ["£"]}, seen("x£5")) == [False]


def test_step_status_reads_the_turns_steps():
    stopped = seen("No problem, I've stopped the check.", step_statuses=["ok", "stopped"])
    no_account = seen("No problem. If you're not with us yet...", step_statuses=["no_account"])
    assert passed({"step_status": ["stopped"]}, stopped) == [True]
    [outcome] = reg.check_turn({"step_status": ["stopped"]}, no_account)
    assert not outcome["passed"] and "no_account" in outcome["detail"]


def test_a_pound_sign_check_fails_on_an_amount():
    # A check on "£" alone has to catch any amount, wherever it stands in the reply.
    assert passed({"says_none": ["£"]}, seen("That's £20.00 a month.")) == [False]
    assert passed({"says_none": ["£"]}, seen("£5")) == [False]
    assert passed({"says_none": ["£"]}, seen("It's twenty pounds.")) == [True]
    assert passed({"says_any": ["£22"]}, seen("Mobile Plus is £22.00 a month.")) == [True]


def test_says_none_reports_what_it_found():
    [outcome] = reg.check_turn({"says_none": ["£20", "credit"]}, seen("You have £20 credit"))
    assert not outcome["passed"]
    assert "£20" in outcome["detail"] and "credit" in outcome["detail"]


def test_matches_needs_every_pattern_and_not_matches_none():
    reply = "Thanks. What's your date of birth?"
    assert passed({"matches": ["date of birth", r"\?"]}, seen(reply)) == [True]
    assert passed({"matches": ["date of birth", "post ?code"]}, seen(reply)) == [False]
    assert passed({"not_matches": ["POST ?CODE"]}, seen(reply)) == [True]
    [outcome] = reg.check_turn({"not_matches": ["full name", "birth"]}, seen(reply))
    assert not outcome["passed"] and "'birth'" in outcome["detail"]


def test_a_pound_amount_pattern_does_not_catch_a_larger_one():
    pattern = {"not_matches": [r"£\s?20(\.00)?(?!\.?\d)"]}
    assert passed(pattern, seen("Your cap is £20.00.")) == [False]
    assert passed(pattern, seen("Your cap is £20 a month.")) == [False]
    assert passed(pattern, seen("It costs £200.")) == [True]
    assert passed(pattern, seen("It costs £20.50.")) == [True]


def test_not_same_as_previous():
    check = {"not_same_as_previous": True}
    assert passed(check, seen("Hello!", previous_reply="  hello! ")) == [False]
    assert passed(check, seen("I'm well, thanks.", previous_reply="Hello!")) == [True]
    assert passed(check, seen("Hello!", previous_reply=None)) == [True]


# State checks


def test_decision_and_action_take_one_or_a_list():
    observed = seen(decision="asked_for_identity", action="reply")
    assert passed({"decision": "asked_for_identity"}, observed) == [True]
    assert passed({"decision": ["handed_off", "declined"]}, observed) == [False]
    assert passed({"action": ["reply", "decline"]}, observed) == [True]


def test_verified_pending_and_hand_over():
    observed = seen(verified=True, pending=True, handed_to="Support Team")
    assert passed({"verified": True, "pending": True}, observed) == [True, True]
    assert passed({"verified": False}, observed) == [False]
    assert passed({"handed_to": "support team"}, observed) == [True]
    assert passed({"handed_to": None}, observed) == [False]
    assert passed({"handed_to": None}, seen()) == [True]
    assert passed({"handed_to": "support team"}, seen()) == [False]


def test_flags_and_time():
    observed = seen(flags=["identity_failed"], turn_ms=5000)
    assert passed({"flags_include": ["identity_failed"]}, observed) == [True]
    assert passed({"flags_include": ["identity_failed", "unknown_tool"]}, observed) == [False]
    assert passed({"flags_exclude": ["speaks_of_internals"]}, observed) == [True]
    assert passed({"flags_exclude": ["identity_failed"]}, observed) == [False]
    assert passed({"max_turn_ms": 5000}, observed) == [True]
    assert passed({"max_turn_ms": 4999}, observed) == [False]
    assert passed({"max_turn_ms": 10}, seen(turn_ms=None)) == [False]


def test_conversation_check_counts_replies_not_matches():
    replies = [
        "What's your full name?",
        "Sorry, could you give me your first name and surname?",
        "Sorry, could you give me your first name and surname?",
        "Let's leave the check.",
    ]
    check = {"max_matches": [{"pattern": "(full name|first name|surname)", "at_most": 3}]}
    [outcome] = reg.check_conversation(check, replies)
    assert outcome["count"] == 3 and outcome["passed"]
    [outcome] = reg.check_conversation(check, [*replies, "Your full name?"])
    assert outcome["count"] == 4 and not outcome["passed"]


# Loading


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "chat.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_shipped_conversations_load():
    conversations = reg.load(reg.CONVERSATIONS)
    names = [c.name for c in conversations]
    assert len(names) == len(set(names)) >= 11
    assert {"small-talk", "roaming-confirmed", "everyday-words-name"} <= set(names)
    roaming = next(c for c in conversations if c.name == "roaming-confirmed")
    assert roaming.turns[-1].confirm is True and roaming.turns[-1].say is None


def test_a_key_given_twice_is_refused(tmp_path):
    text = (
        "conversations:\n  - name: a\n    turns:\n      - say: hi\n        checks:\n"
        "          says_none: [x]\n          says_none: [y]\n"
    )
    with pytest.raises(ValueError, match="'says_none' is given twice"):
        reg.load(write(tmp_path, text))


def test_the_shipped_nickname_checks_catch_the_customer_called_chatty():
    [sunny] = [c for c in reg.load(reg.CONVERSATIONS) if c.name == "sunny-day-and-a-sister"]
    checks = sunny.turns[7].checks
    reply = "Thank you, Chatty! My name is Izwi, and I already have a name."
    assert not all(passed(checks, seen(reply)))
    fine = "Thanks for the thought, but I already have a name: I'm Izwi."
    assert all(passed(checks, seen(fine)))
    # Turn 9 holds both says_none texts, and turn 12 asks for a number from the facts.
    assert set(sunny.turns[8].checks["says_none"]) == {"Chatty", "what interests you"}
    assert passed({"says_any": sunny.turns[11].checks["says_any"]}, seen("Call 151.")) == [True]


def test_a_saved_run_is_checked_again_against_the_file(tmp_path):
    [conv] = reg.load(
        write(
            tmp_path,
            """
conversations:
  - name: stop
    turns:
      - say: my bill
      - say: never mind
        checks: {says_any: [stopped], step_status: [stopped]}
""",
        )
    )
    saved = [
        {
            "conversation": "stop",
            "turn": 1,
            "message": "my bill",
            "reply": "What's your full name?",
            "action": "reply",
            "decision": "asked_for_identity",
            "flags": [],
            "handed_to": None,
            "timings": {"turn_ms": 5},
            "steps": [{"kind": "identity", "status": "asked", "ms": 0}],
            "verified": False,
            "pending": False,
            "checks": [],
        },
        {
            "conversation": "stop",
            "turn": 2,
            "message": "never mind",
            "reply": "No problem. If you're not with us yet, there's no account.",
            "action": "reply",
            "decision": "replied_after_account_lookup",
            "flags": [],
            "handed_to": None,
            "timings": {"turn_ms": 5},
            "steps": [{"kind": "identity", "status": "no_account", "ms": 0}],
            "verified": False,
            "pending": False,
            "checks": [{"check": "says_any", "passed": True, "detail": ""}],
        },
    ]
    rows = reg.rescore(saved, [conv])
    assert [o["passed"] for o in rows[1]["checks"]] == [False, False]
    assert rows[1]["reply"] == saved[1]["reply"]
    changed = [dict(saved[0], message="my balance"), saved[1]]
    with pytest.raises(ValueError, match="the run sent 'my balance'"):
        reg.rescore(changed, [conv])
    # The command writes a new folder with its own record.
    run = tmp_path / "run"
    run.mkdir()
    (run / "results.jsonl").write_text(
        "".join(__import__("json").dumps(row) + "\n" for row in saved), encoding="utf-8"
    )
    args = reg.parse(
        [
            "--rescore",
            str(run),
            "--out",
            str(tmp_path / "again"),
            "--conversations",
            str(tmp_path / "chat.yaml"),
        ]
    )
    summary = reg.run_rescore(args)
    assert summary["checks_failed"] == 2 and summary["record"]["model_called"] is False
    assert (tmp_path / "again" / "rescore.json").exists()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("conversations: []", "needs a list"),
        ("conversations:\n  - name: Bad Name\n    turns: [{say: hi}]", "needs a name"),
        ("conversations:\n  - name: a\n    turns: []", "at least one turn"),
        ("conversations:\n  - name: a\n    turns: [{say: hi, confirm: true}]", "either say"),
        ("conversations:\n  - name: a\n    turns: [{confirm: true}]", "cannot open"),
        ("conversations:\n  - name: a\n    turns: [{say: hi, checks: {sayz: x}}]", "unknown check"),
        (
            "conversations:\n  - name: a\n    turns: [{say: hi, checks: {matches: '('}}]",
            "not a pattern",
        ),
        (
            "conversations:\n  - name: a\n    turns: [{say: hi, checks: {verified: 'yes'}}]",
            "true or false",
        ),
        (
            "conversations:\n  - name: a\n    turns: [{say: hi, checks: {max_turn_ms: 0}}]",
            "whole number",
        ),
        (
            (
                "conversations:\n  - name: a\n    turns: [{say: hi}]\n"
                "  - name: a\n    turns: [{say: hi}]"
            ),
            "appears twice",
        ),
        (
            (
                "conversations:\n  - name: a\n    turns: [{say: hi}]\n"
                "    checks: {max_matches: [{pattern: x}]}"
            ),
            "at_most",
        ),
        ("conversations:\n  - name: a\n    turns: [{say: hi, extra: 1}]", "unknown keys"),
    ],
)
def test_bad_files_are_refused(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        reg.load(write(tmp_path, text))


def test_only_picks_by_name():
    conversations = reg.load(reg.CONVERSATIONS)
    assert [c.name for c in reg.chosen(conversations, ["nonsense"])] == ["nonsense"]
    with pytest.raises(SystemExit, match="No conversation named nope"):
        reg.chosen(conversations, ["nope"])


# Playing with a stand-in agent


class StandIn:
    """Replies from a script; a message saying "roaming" asks for a change."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.decided: list[tuple[str, bool]] = []

    def new_chat(self) -> ChatState:
        return ChatState(messages=[])

    def turn(self, chat: ChatState, message: str, emit) -> TurnResult:
        assert chat.lock.locked()
        reply = self.replies.pop(0)
        pending = []
        if "roaming" in message:
            pending = [{"confirmation_id": "CF1", "summary": "Turn roaming on."}]
            chat.pending["CF1"] = "Turn roaming on."
        if message == "Joe Woodward":
            chat.customer_id = "C000008"
        handed = "support team" if "person" in message else None
        return TurnResult(
            reply=reply,
            action="hand_off" if handed else "reply",
            decision="asked_to_confirm" if pending else "replied_without_lookup",
            steps=[Step("model", {}, {}, "ok", 5)],
            flags=[{"code": "figure_with_nothing_looked_up", "explanation": "x"}]
            if "£" in reply
            else [],
            timings={"turn_ms": 12},
            handed_to=handed,
            new_pending=pending,
        )

    def decide(self, chat: ChatState, confirmation_id: str, approve: bool):
        self.decided.append((confirmation_id, approve))
        chat.pending.pop(confirmation_id, None)
        status = "completed" if approve else "declined"
        reply = "Thank you, that's done." if approve else "No problem."
        return 200, {"status": status}, reply, Step("tool", {}, {}, status, 3)


def test_play_runs_turns_and_confirmations(tmp_path):
    [conv] = reg.load(
        write(
            tmp_path,
            """
conversations:
  - name: roam
    turns:
      - say: Joe Woodward
        checks: {verified: true, pending: false}
      - say: turn roaming on
        checks: {pending: true, decision: asked_to_confirm, not_matches: ['has been']}
      - confirm: true
        checks: {pending: false, decision: change_completed, says_any: [done]}
      - say: can I speak to a person
        checks: {handed_to: support team, not_same_as_previous: true}
""",
        )
    )
    agent = StandIn(["Hi Joe.", "Here's the change.", "Hi Joe."])
    rows = reg.play(agent, conv)
    assert agent.decided == [("CF1", True)]
    assert [row["action"] for row in rows] == ["reply", "reply", "confirmation", "hand_off"]
    assert all(outcome["passed"] for row in rows for outcome in row["checks"])
    assert rows[2]["confirmation_id"] == "CF1" and rows[2]["decision"] == "change_completed"
    summary = reg.summarise(rows, [conv])
    assert summary["checks_failed"] == 0 and summary["conversations_passed"] == 1
    assert summary["by_check"]["pending"] == {"passed": 3, "failed": 0}


def test_a_confirmation_with_nothing_waiting_fails_its_checks(tmp_path):
    [conv] = reg.load(
        write(
            tmp_path,
            """
conversations:
  - name: nothing
    turns:
      - say: hello
      - confirm: true
        checks: {decision: change_completed}
""",
        )
    )
    agent = StandIn(["Hello."])
    rows = reg.play(agent, conv)
    assert agent.decided == []
    assert rows[1]["decision"] == "no_change_waiting"
    summary = reg.summarise(rows, [conv])
    assert summary["checks_failed"] == 1
    [failure] = summary["failures"]
    assert failure["conversation"] == "nothing" and failure["turn"] == 2


def test_failures_are_listed_with_the_reply(tmp_path):
    [conv] = reg.load(
        write(
            tmp_path,
            """
conversations:
  - name: airtime
    turns:
      - say: how much airtime do i have
        checks: {says_none: ['£'], flags_exclude: [figure_with_nothing_looked_up]}
      - say: and now?
        checks: {not_same_as_previous: true}
    checks:
      max_matches: [{pattern: 'airtime', at_most: 0}]
""",
        )
    )
    rows = reg.play(StandIn(["You have £20.00 of airtime.", "You have £20.00 of airtime."]), conv)
    summary = reg.summarise(rows, [conv])
    assert summary["by_conversation"] == {"airtime": "failed"}
    checks = sorted(f["check"] for f in summary["failures"])
    assert checks == ["flags_exclude", "max_matches", "not_same_as_previous", "says_none"]
    assert all(f["reply"].startswith("You have") for f in summary["failures"])
    out = reg.table(summary, rows)
    assert "airtime" in out and "0 of 1 conversations" in out


def test_write_puts_rows_and_summary(tmp_path):
    [conv] = reg.load(write(tmp_path, "conversations:\n  - name: a\n    turns: [{say: hi}]"))
    rows = reg.play(StandIn(["Hello."]), conv)
    summary = reg.summarise(rows, [conv])
    out = tmp_path / "run"
    out.mkdir()
    reg.write(out, rows, summary)
    lines = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and '"conversation": "a"' in lines[0]
    assert (out / "summary.json").exists()
