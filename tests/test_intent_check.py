"""The check of the label step against written labels, with a stand-in model."""

import importlib.util
import json
from pathlib import Path

import httpx
import pytest
import yaml

from chihozhwagroup.ollama import OllamaClient

SCRIPTS = Path(__file__).parent.parent / "scripts"


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = script("intent_check")


def labeller(replies: list[str], seen: list | None = None) -> OllamaClient:
    waiting = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        chunks = [
            {"message": {"role": "assistant", "content": waiting.pop(0)}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 300, "eval_count": 9},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return OllamaClient("labeller", num_ctx=12288, transport=httpx.MockTransport(handler))


def given(intent_name: str, team: str = "none") -> str:
    return json.dumps({"intent": intent_name, "team": team})


def written(tmp_path: Path, messages: list[dict]) -> Path:
    path = tmp_path / "messages.yaml"
    path.write_text(yaml.safe_dump({"messages": messages}), encoding="utf-8")
    return path


def options(tmp_path: Path, path: Path):
    return check.parse(["--messages", str(path), "--out", str(tmp_path / "out")])


def many(label: str, count: int, team: str | None = None, start: int = 0) -> list[dict]:
    return [
        {"id": f"{label}-{start + n}", "message": f"{label} {n}", "label": label}
        | ({"team": team} if team else {})
        for n in range(count)
    ]


def test_the_counts_and_the_confusion_table(tmp_path):
    messages = [
        {"id": "q1", "message": "price of fibre?", "label": "question"},
        {"id": "q2", "message": "and for Spain?", "label": "question", "previous": ["roaming?"]},
        {"id": "a1", "message": "my bill", "label": "account"},
        {"id": "h1", "message": "a person", "label": "hand_off", "team": "support team"},
        {"id": "h2", "message": "complain", "label": "hand_off", "team": "complaints team"},
        {"id": "o1", "message": "poem", "label": "off_topic"},
    ]
    seen: list = []
    replies = [
        given("question"),
        given("off_topic"),  # a question turned away: the costly error
        "not json",  # a label that failed
        given("hand_off", "support team"),
        given("hand_off", "support team"),  # the wrong team
        given("off_topic"),
    ]
    args = options(tmp_path, written(tmp_path, messages))
    summary = check.run(args, client=labeller(replies, seen))
    # Agreement is on the label alone: h2 agrees, with the wrong team.
    assert summary["agreement"]["count"] == 4 and summary["agreement"]["of"] == 6
    assert summary["agreement"]["interval"] == "Wilson"
    assert summary["by_label"]["question"]["count"] == 1
    assert summary["by_label"]["account"]["count"] == 0
    assert summary["by_label"]["greeting"] == {"count": 0, "of": 0}
    table = summary["confusion"]["rows_written_columns_given"]
    assert table["question"]["off_topic"] == 1 and table["account"]["failed"] == 1
    assert table["hand_off"]["hand_off"] == 2
    turned = summary["question_or_account_labelled_off_topic"]
    assert (turned["count"], turned["of"]) == (1, 3)
    teams = summary["hand_off_team_right"]
    assert (teams["of_hand_off_messages"]["count"], teams["of_hand_off_messages"]["of"]) == (1, 2)
    assert teams["of_those_labelled_hand_off"]["of"] == 2
    assert summary["failed"] == {"count": 1, "ids": ["a1"]}
    assert summary["pass_mark"]["met"] is False
    # The earlier messages were shown to the labeller.
    assert "- roaming?" in seen[1]["messages"][-1]["content"]
    rows = [json.loads(line) for line in (args.out / "rows.jsonl").read_text().splitlines()]
    assert [row["got"] for row in rows] == [
        "question",
        "off_topic",
        "failed",
        "hand_off",
        "hand_off",
        "off_topic",
    ]
    assert json.loads((args.out / "summary.json").read_text()) == summary
    assert summary["record"]["settings"]["label_tokens"] > 0


def test_the_pass_mark_is_read_on_the_counts_at_its_edges(tmp_path):
    # 50 questions with 1 turned away; 10 hand-overs with 9 to the right team; 90% agree.
    messages = many("question", 50) + many("hand_off", 10, "account team")
    replies = (
        [given("off_topic")]
        + [given("question")] * 49
        + [given("hand_off", "support team")]
        + [given("hand_off", "account team")] * 9
    )
    summary = check.run(options(tmp_path, written(tmp_path, messages)), client=labeller(replies))
    clauses = summary["pass_mark"]["clauses"]
    assert (clauses["agreement"]["count"], clauses["agreement"]["of"]) == (59, 60)
    assert clauses["question_or_account_labelled_off_topic"]["met"] is True
    assert clauses["team_right_of_hand_off_messages"]["met"] is True
    assert summary["pass_mark"]["met"] is True
    # One more turned away, and the clause fails.
    more = many("question", 50) + many("hand_off", 10, "account team")
    replies = (
        [given("off_topic")] * 2
        + [given("question")] * 48
        + [given("hand_off", "account team")] * 10
    )
    again = check.run(
        check.parse(["--messages", str(written(tmp_path, more)), "--out", str(tmp_path / "again")]),
        client=labeller(replies),
    )
    assert again["pass_mark"]["clauses"]["question_or_account_labelled_off_topic"]["met"] is False
    assert again["pass_mark"]["met"] is False


def test_the_decline_route_pass_mark_is_read_on_the_counts_at_its_edges(tmp_path):
    # 50 messages that are not off topic, one of them a greeting labelled off_topic (a
    # wrong decline: every written label but off_topic counts, not question and account
    # alone); 10 off-topic messages, 9 labelled so.
    messages = (
        many("greeting", 1)
        + many("question", 20)
        + many("account", 19)
        + many("hand_off", 10, "account team")
        + many("off_topic", 10)
    )
    replies = (
        [given("off_topic")]
        + [given("question")] * 20
        + [given("account")] * 19
        + [given("question")] * 10  # hand-overs read as questions: not a decline
        + [given("off_topic")] * 9
        + [given("greeting")]
    )
    summary = check.run(options(tmp_path, written(tmp_path, messages)), client=labeller(replies))
    route = summary["decline_route"]
    clauses = route["pass_mark"]["clauses"]
    assert (
        clauses["not_off_topic_labelled_off_topic"]["count"],
        clauses["not_off_topic_labelled_off_topic"]["of"],
    ) == (1, 50)
    assert clauses["not_off_topic_labelled_off_topic"]["met"] is True
    assert (
        clauses["off_topic_labelled_off_topic"]["count"],
        clauses["off_topic_labelled_off_topic"]["of"],
    ) == (9, 10)
    assert clauses["off_topic_labelled_off_topic"]["met"] is True
    assert route["pass_mark"]["met"] is True
    assert route["wrongly_declined_ids"] == ["greeting-0"]
    assert route["wrongly_declined_by_written_label"] == {
        "question": 0,
        "account": 0,
        "hand_off": 0,
        "greeting": 1,
    }
    assert route["pass_mark"]["as_set"] == check.DECLINE_ROUTE_PASS_MARK
    # The other mark is worked out beside it, and here fails on the teams.
    assert summary["pass_mark"]["met"] is False
    # One more wrong decline, and one fewer off-topic message caught: both clauses fail.
    replies = (
        [given("off_topic")] * 2
        + [given("question")] * 19
        + [given("account")] * 19
        + [given("question")] * 10
        + [given("off_topic")] * 8
        + [given("greeting")] * 2
    )
    again = check.run(
        check.parse(
            ["--messages", str(written(tmp_path, messages)), "--out", str(tmp_path / "again")]
        ),
        client=labeller(replies),
    )
    failed = again["decline_route"]["pass_mark"]
    assert [clause["met"] for clause in failed["clauses"].values()] == [False, False]
    assert failed["met"] is False


@pytest.mark.parametrize(
    ("messages", "says"),
    [
        ([{"id": "a", "message": "hi", "label": "chat"}], "label not in"),
        ([{"id": "a", "message": "hi", "label": "hand_off"}], "no team"),
        ([{"id": "a", "message": "hi", "label": "question", "team": "support team"}], "has a team"),
        (
            [{"id": "a", "message": "hi", "label": "greeting"}] * 2,
            "used before",
        ),
        ([{"id": "a", "message": "", "label": "greeting"}], "no message"),
        ([{"id": "a", "message": "hi", "label": "greeting", "previous": [1]}], "not a list"),
        ([{"id": "a", "message": "hi", "label": "greeting", "colour": "x"}], "do not read"),
    ],
)
def test_a_messages_file_with_a_fault_is_refused(tmp_path, messages, says):
    with pytest.raises(SystemExit, match=says):
        check.load(written(tmp_path, messages))


def test_an_output_folder_that_exists_is_refused(tmp_path):
    path = written(tmp_path, [{"id": "a", "message": "hi", "label": "greeting"}])
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit, match="exists"):
        check.run(options(tmp_path, path), client=labeller([]))


def test_one_earlier_message_may_be_plain_text_and_hard_and_note_are_kept_aside(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(
        "- id: a\n  message: and for Spain?\n  label: question\n"
        "  previous: How much is roaming?\n  hard: true\n  note: a follow-up\n"
    )
    (item,) = check.load(path)
    assert item["previous"] == ["How much is roaming?"]


def test_a_message_that_is_a_worked_example_is_counted_without_being_read():
    text, _ = check.intent.EXAMPLES[0]
    assert check.as_example("  " + text.upper() + " ")
    assert not check.as_example("something else entirely")
