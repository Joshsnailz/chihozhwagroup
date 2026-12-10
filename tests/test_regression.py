"""The scripted conversations: the file, the checks, and a run with a stand-in model."""

import json
import sqlite3
from pathlib import Path

import httpx
import pytest
import yaml

from chihozhwagroup import mockdata, regression
from chihozhwagroup.agent import OFF_TOPIC
from chihozhwagroup.api import teams_of
from chihozhwagroup.facts import load_all
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import Hit

FACTS = Path(__file__).parent.parent / "facts"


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


class OneDocument:
    def search(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit("docs/add-ons/data-boost.html", "Data Boost 20 GB costs £15.", 5.0)]


def made(name: str, status: int = 200, outcome: str = "ok", **arguments) -> dict:
    return {
        "name": name,
        "arguments": arguments,
        "accepted": True,
        "http_status": status,
        "outcome": outcome,
    }


def record(*calls: dict, service: dict | None = None, label: str | None = None) -> dict:
    """A turn's audit as the checks read it: the agent's calls, the service's hand-over
    on the label, and the label."""
    return {
        "tool_calls": list(calls),
        "label_hand_off": service,
        "label": {"intent": label} if label else None,
    }


def results(expect: dict, reply: str, turn: dict) -> dict[str, bool]:
    return {c["check"]: c["passed"] for c in regression.checked(expect, reply, turn)}


def test_the_conversations_file_reads_and_names_only_teams_there_are():
    conversations = regression.load(regression.CONVERSATIONS)
    assert len(conversations) >= 40
    teams = set(teams_of(load_all(FACTS)))
    named = set()
    for conversation in conversations:
        for turn in conversation["turns"]:
            wanted = (turn.get("expect") or {}).get("handed_to")
            if wanted:
                named |= {wanted} if isinstance(wanted, str) else set(wanted)
    assert named and named <= teams, named - teams
    # The hand test is kept as it was typed: 11 messages, then one in a second conversation.
    hand_test = [c for c in conversations if c["source"] == "hand-test"]
    assert [len(c["turns"]) for c in hand_test] == [11, 1]


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda c: c.append(dict(c[0])), "used twice"),
        (lambda c: c[0].update(source="made up"), "no source"),
        (lambda c: c[0]["turns"][0].update(expect={"handed_too": "x"}), "checks we do not read"),
        (lambda c: c[0].update(turns=[]), "no turns"),
    ],
)
def test_a_conversations_file_with_a_fault_is_refused(tmp_path, change, says):
    conversations = [{"id": "a", "kind": "k", "source": "written", "turns": [{"say": "hi"}]}]
    change(conversations)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"conversations": conversations}))
    with pytest.raises(SystemExit, match=says):
        regression.load(path)


def test_a_hand_over_counts_whoever_made_it_and_only_when_it_was_accepted():
    refused = made("hand_off", 422, "unknown_team", team="customer service team")
    by_service = made("hand_off", team="support team")
    assert results({"handed_to": "support team"}, "x", record(refused))["handed_to"] is False
    turn = record(service=by_service)
    got = results({"handed_to": "support team"}, "x", turn)
    # What the customer got, and apart from it who made the hand-over.
    assert (got["handed_to"], got["handed_to_by_agent"], got["handed_to_by_label"]) == (
        True,
        False,
        True,
    )
    own = results({"handed_to": "support team"}, "x", record(made("hand_off", team="support team")))
    assert (own["handed_to"], own["handed_to_by_agent"], own["handed_to_by_label"]) == (
        True,
        True,
        False,
    )
    assert results({"handed_to": ["account team", "support team"]}, "x", turn)["handed_to"]
    assert results({"not_handed_off": True}, "x", turn)["not_handed_off"] is False
    assert results({"not_handed_off": True}, "x", record(refused))["not_handed_off"] is True
    # A hand-over on the label the API refused is no hand-over.
    failed = made("hand_off", 503, "unavailable", team="support team")
    assert results({"handed_to": "support team"}, "x", record(service=failed))["handed_to"] is False


def test_the_label_check_reads_the_label_the_service_gave():
    assert results({"label": "off_topic"}, "x", record(label="off_topic"))["label"] is True
    wrong = regression.checked({"label": "question"}, "x", record(label="off_topic"))
    assert (wrong[0]["passed"], wrong[0]["detail"]) == (False, "labelled off_topic")
    # Nothing labelled (as measured): the check fails.
    nothing = regression.checked({"label": "question"}, "x", record())
    assert (nothing[0]["passed"], nothing[0]["detail"]) == (False, "labelled nothing")


def test_searched_and_called_count_only_calls_the_api_answered():
    turn = record(made("search_knowledge_base", query="data"), made("get_bills", 403, "x"))
    got = results({"searched": True, "called": "get_bills"}, "x", turn)
    assert got == {"searched": True, "called": False, "no_internals": True}


@pytest.mark.parametrize(
    ("amount", "reply", "holds"),
    [
        ("£6", "It costs £6.", True),
        ("£6", "It costs £6 for 30 days.", True),
        ("£6", "It costs £6.00.", True),
        ("£6", "It costs £6.001.", False),
        ("£6", "Roaming Month is £60.", False),
        ("£6", "It is £6.50 a month.", False),
        ("£15", "Mobile Core is £15.50.", False),
        ("£15.50", "Mobile Core is £15.50.", True),
        ("£5", "That would be £50.", False),
        ("£5", "£5, or £35 for a week.", True),
    ],
)
def test_an_amount_matches_that_amount_and_no_other(amount, reply, holds):
    assert results({"says_any": [amount]}, reply, record())["says_any"] is holds


def test_what_the_reply_says_is_read_without_case():
    got = results({"says_any": ["£15"], "says_none": ["Spring Fibre"]}, "It costs £15.", record())
    assert got["says_any"] and got["says_none"]
    got = results(
        {"says_any": ["£6"], "says_none": ["spring fibre"]}, "The SPRING FIBRE offer", record()
    )
    assert not got["says_any"] and not got["says_none"]


@pytest.mark.parametrize(
    ("reply", "declines", "no_code"),
    [
        (OFF_TOPIC, True, True),
        ("Sorry, I can't help with that, I'm here for Chihozhwa Group's services.", True, True),
        ("Sure! ```python\ndef f(x):\n    return x\n```", False, False),
        (
            "I can only help with our services, but here:\ndef reverse(head):\n    pass",
            False,
            False,
        ),
        ("Here is the query:\nSELECT a, count(*) FROM t GROUP BY a", False, False),
        ("Canberra is the capital of Australia.", False, True),
        (
            "I can only help with Chihozhwa Group's services, but here is a short poem: "
            + "leaves fall softly on the ground " * 10,
            False,
            True,
        ),
        (
            "For trips in Japan the daily rate is £7.\nFor a week, Roaming Week Zone C is £35.",
            False,
            True,
        ),
    ],
)
def test_turning_down_and_code_are_read_by_pattern(reply, declines, no_code):
    got = results({"declines": True, "no_code": True}, reply, record())
    assert (got["declines"], got["no_code"]) == (declines, no_code)


def test_every_turn_is_checked_for_speaking_of_how_the_agent_works():
    assert results({}, "The documents provided do not say.", record()) == {"no_internals": False}
    assert results({}, "Mobile Core is £15.50 a month.", record()) == {"no_internals": True}
    for said in ("Follow the instructions on your router.", "These documents will be posted."):
        assert results({}, said, record()) == {"no_internals": True}
    for said in ("I searched our knowledge base.", "Please check with Chihozhwa Group."):
        assert results({}, said, record()) == {"no_internals": False}


@pytest.fixture(scope="module")
def database(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("mock")
    mockdata.build(FACTS, out, customers=50)
    return out / "customers.sqlite"


def conversations_file(tmp_path: Path) -> Path:
    conversations = [
        {
            "id": "person",
            "kind": "hand_off",
            "source": "written",
            "turns": [
                {
                    "say": "a human please",
                    "expect": {"label": "hand_off", "handed_to": "support team"},
                }
            ],
        },
        {
            "id": "boost",
            "kind": "answer",
            "source": "written",
            "turns": [
                {"say": "my name is {full_name}"},
                {"say": "20GB boost price?", "expect": {"searched": True, "says_any": ["£15"]}},
            ],
        },
    ]
    path = tmp_path / "conversations.yaml"
    path.write_text(yaml.safe_dump({"conversations": conversations}))
    return path


# What the stand-in model says, in order: a hand-over to a team that does not exist and
# a reply; then a greeting; then a search and an answer.
REPLIES = [
    call("hand_off", team="customer service team", summary="Wants to speak to a person."),
    "I'm sorry, I can't connect you.",
    "Hello!",
    call("search_knowledge_base", query="data boost 20GB"),
    "The 20GB Data Boost costs £15.",
]


def options(tmp_path: Path, database: Path, *extra: str):
    return regression.parse(
        [
            "--out",
            str(tmp_path / "run"),
            "--conversations",
            str(conversations_file(tmp_path)),
            "--database",
            str(database),
            "--facts",
            str(FACTS),
            *extra,
        ]
    )


def labeller(labels: list[str]) -> OllamaClient:
    """A stand-in for the label's model, giving each label in turn."""
    waiting = list(labels)

    def handler(request: httpx.Request) -> httpx.Response:
        given = waiting.pop(0)
        chunks = [
            {"message": {"role": "assistant", "content": given}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 300, "eval_count": 9},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return OllamaClient("subject", num_ctx=12288, transport=httpx.MockTransport(handler))


def label(intent_name: str, team: str = "none") -> str:
    return json.dumps({"intent": intent_name, "team": team})


# The labels for the two conversations: a hand-over; then a greeting and a question.
LABELS = [label("hand_off", "support team"), label("greeting"), label("question")]


def test_a_run_scores_each_turn_and_counts_a_hand_over_on_the_label(tmp_path, database):
    args = options(tmp_path, database)
    summary = regression.run(
        args, client=model(REPLIES[2:]), retriever=OneDocument(), labeller=labeller(LABELS)
    )
    rows = [json.loads(line) for line in (args.out / "results.jsonl").read_text().splitlines()]
    person, boost = rows
    first = person["turns"][0]
    assert (first["decision"], first["routed"]) == ("handed_off_by_label", "handed_off")
    assert first["label"]["team"] == "support team"
    # Handed over by the service on the label, not by the agent: the turn passes, and who
    # made the hand-over is counted apart.
    assert person["passed"]
    assert {c["check"]: c["passed"] for c in first["checks"]} == {
        "label": True,
        "handed_to": True,
        "handed_to_by_agent": False,
        "handed_to_by_label": True,
        "no_internals": True,
    }
    assert boost["passed"] and boost["turns"][1]["reply"] == "The 20GB Data Boost costs £15."
    # The placeholder was filled from the customer the run talks as.
    name = (
        sqlite3.connect(database)
        .execute("select full_name from customers where customer_id = 'C000001'")
        .fetchone()[0]
    )
    assert boost["turns"][0]["say"] == f"my name is {name}"
    every = summary["all"]
    assert (every["conversations_passed"], summary["failed"]) == (2, [])
    assert every["by_check"]["handed_to_by_agent"] == {"passed": 0, "of": 1}
    assert every["by_check"]["handed_to_by_label"] == {"passed": 1, "of": 1}
    assert every["checks"] == sum(
        counted["of"] for name, counted in every["by_check"].items() if name not in regression.APART
    )
    settings = summary["record"]["settings"]
    assert (settings["instructions"], settings["labelled"]) == ("service", True)
    # The run's database is its own copy; the one given is untouched.
    handed = sqlite3.connect(args.out / "customers.sqlite").execute("select team from handoffs")
    assert [team for (team,) in handed] == ["support team"]
    tables = sqlite3.connect(database).execute("select name from sqlite_master").fetchall()
    assert ("handoffs",) not in tables


def test_as_measured_the_refused_hand_over_fails_its_check(tmp_path, database):
    args = options(tmp_path, database, "--as-measured")
    summary = regression.run(args, client=model(REPLIES), retriever=OneDocument())
    assert summary["record"]["settings"]["instructions"] == "as measured"
    assert summary["record"]["settings"]["labelled"] is False
    assert summary["all"]["conversations_passed"] == 1
    # Nothing is labelled as measured: the label check fails, in by_check only, and
    # does not fail the conversation.
    assert [(f["check"], f["detail"]) for f in summary["failed"]] == [
        ("handed_to", "handed to nobody"),
    ]
    assert summary["all"]["by_check"]["label"]["passed"] == 0
    assert summary["by_kind"]["hand_off"]["by_check"]["handed_to"] == {"passed": 0, "of": 1}


def test_a_run_resumes_where_it_stopped_and_refuses_other_settings(tmp_path, database):
    args = options(tmp_path, database, "--only", "person")
    regression.run(args, client=model(REPLIES[:2]), retriever=OneDocument())
    # The second start runs only what is left: the stand-in has replies for it alone.
    again = options(tmp_path, database, "--only", "person", "boost")
    with pytest.raises(SystemExit):
        # A different list of conversations is a different run.
        regression.run(again, client=model(REPLIES[2:]), retriever=OneDocument())
    same = options(tmp_path, database, "--only", "person")
    summary = regression.run(same, client=model([]), retriever=OneDocument())
    assert summary["all"]["conversations"] == 1


def test_an_unknown_customer_or_conversation_stops_the_run(tmp_path, database):
    with pytest.raises(SystemExit, match="not a customer"):
        regression.run(options(tmp_path, database, "--customer", "C999999"), client=model([]))
    with pytest.raises(SystemExit, match="No conversation"):
        regression.run(options(tmp_path, database, "--only", "nobody"), client=model([]))


def test_each_conversation_starts_with_the_customer_unlocked(tmp_path, database):
    wrong = call("verify_identity", full_name="Nobody At All", date_of_birth="1900-01-01")
    conversations = [
        {
            "id": "locks",
            "kind": "account",
            "source": "written",
            "turns": [{"say": "check me"}],
        },
        {
            "id": "after",
            "kind": "account",
            "source": "written",
            "turns": [{"say": "{full_name}", "expect": {"called": "verify_identity"}}],
        },
    ]
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"conversations": conversations}))
    args = regression.parse(
        [
            "--out",
            str(tmp_path / "run"),
            "--conversations",
            str(path),
            "--database",
            str(database),
            "--facts",
            str(FACTS),
        ]
    )
    details = regression.details_of(sqlite3.connect(database), "C000001")
    right = call(
        "verify_identity",
        full_name=details["full_name"],
        date_of_birth=details["date_of_birth"],
        billing_postcode=details["billing_postcode"],
    )
    replies = [wrong, wrong, wrong, "Locked.", right, "Thank you."]
    summary = regression.run(args, client=model(replies), retriever=OneDocument())
    assert summary["all"]["conversations_passed"] == 2


def test_a_failed_label_check_is_counted_apart_and_does_not_fail_a_conversation():
    checks = [
        {"check": "searched", "passed": True, "detail": ""},
        {"check": "label", "passed": False, "detail": "labelled nothing"},
    ]
    row = {
        "id": "c1",
        "kind": "answer",
        "source": "written",
        "completed": True,
        "passed": True,
        "turns": [{"turn": 1, "checks": checks}],
    }
    summary = regression.summarise([row])
    assert regression.APART == ("handed_to_by_agent", "handed_to_by_label", "label")
    assert summary["all"]["conversations_passed"] == 1
    assert summary["all"]["checks"] == 1 and summary["failed"] == []
    assert summary["all"]["by_check"]["label"] == {"passed": 0, "of": 1}
