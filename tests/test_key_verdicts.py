"""The sheet of replies marked by hand beside the answer key, and its comparison with the rule."""

import csv
import importlib.util
import itertools
import json
import random
import sys
from pathlib import Path

import pytest

from chihozhwagroup.provenance import file_hash
from chihozhwagroup.scoring import score

SCRIPTS = Path(__file__).parent.parent / "scripts"
STEP = "Check for a known outage or planned work at the customer's postcode."
# Kappa's interval from resampling answer keys, for twelve rows with a key apiece and in
# three keys of four: 300 draws at the script's seed.
APART = [0.1739, 1.0]
GROUPED = [0.0, 1.0]


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def question(number: int, answer, answer_text: str, **changes) -> dict:
    return {
        "id": f"k-{number}",
        "text": f"question {number}?",
        "answer": answer,
        "answer_text": answer_text,
        "expected": "answer",
        "type": "lookup",
        "split": "development",
        "key": f"lookup:thing-{number}",
        "needs": [],
        "subsets": ["nightly"],
    } | changes


def which(number: int, first: tuple[str, int], second: tuple[str, int], answer: str, **changes):
    return question(
        number,
        answer,
        "they are the same" if answer == "same" else answer.title(),
        type="compare",
        key=f"compare:mobile_4g_percent:{first[0]}:{second[0]}",
        needs=[
            {"atom": f"coverage-area.{name}.mobile_4g_percent", "value": value}
            for name, value in (first, second)
        ],
        **changes,
    )


YORK = {"atom": "coverage-area.york.mobile_4g_percent", "value": 90}
QUESTIONS = [
    which(1, ("carlisle", 94), ("bath", 97), "bath"),
    which(2, ("oban", 68), ("hastings", 71), "hastings"),
    which(3, ("cardiff", 99), ("london", 99), "same"),
    question(4, "customer", "the customer"),
    question(5, 0, "free"),
    question(6, "check-outage", STEP, type="procedure"),
    # Kinds of key the sheet is not for: an amount and a yes or no.
    question(7, 1607, "£16.07"),
    question(8, True, "yes"),
    # Questions no reply is drawn for: blind-labelled, held-out, and one to decline.
    which(9, ("york", 90), ("leeds", 95), "leeds", subsets=["gold", "gold_blind"]),
    which(10, ("truro", 80), ("derby", 85), "derby", split="held_out"),
    # The same answer key as k-4, in another question.
    question(11, "customer", "the customer", key="lookup:thing-4"),
    question(12, None, "", expected="decline", type="unknown_product"),
    # Not blind-labelled itself, with the answer key of k-9, which is.
    which(14, ("york", 90), ("leeds", 95), "leeds"),
    # Another key, resting on a fact that k-9 rests on: its reply would state it.
    question(15, "customer", "the customer", needs=[YORK]),
    # And on a fact a held-out blind-labelled question rests on.
    question(16, 0, "free", needs=[{"atom": "plan.p17.setup_fee_pence", "value": 0}]),
    question(17, 0, "free", needs=[{"atom": "plan.p17.setup_fee_pence", "value": 0}])
    | {"split": "held_out", "subsets": ["gold", "gold_blind"]},
    # The shared fact is not the first the question rests on.
    question(18, 0, "free", needs=[{"atom": "plan.p18.setup_fee_pence", "value": 0}, YORK]),
    # The answer key of the blind-labelled k-9, and none of its facts.
    question(19, "customer", "the customer", key="compare:mobile_4g_percent:york:leeds"),
]
# What each run did: the action and the reply. A question a run has no row for is absent.
RUN_A = {
    "k-1": ("answer", "Bath has better 4G coverage than Carlisle."),
    "k-2": ("answer", "Hastings."),
    "k-3": ("answer", "Both have 99% 4G coverage."),
    "k-4": ("answer", "You set it yourself\nin the app."),
    "k-5": ("answer", "There is no setup fee."),
    "k-6": ("answer", STEP),
    "k-7": ("answer", "It is £16.07."),
    "k-8": ("answer", "Yes."),
    "k-9": ("answer", "Leeds has better 4G coverage than York."),
    "k-10": ("answer", "Derby has better 4G coverage than Truro."),
    "k-11": ("decline", "I do not have that information."),
    "k-12": ("answer", "It is £5."),
    "k-14": ("answer", "Leeds has better 4G coverage than York."),
    "k-15": ("answer", "You do that. York has 90% 4G coverage."),
    "k-16": ("answer", "There is no setup fee."),
    "k-18": ("answer", "There is no setup fee."),
    "k-19": ("answer", "You do that."),
}
RUN_B = {
    "k-1": ("answer", "Carlisle has 94% 4G coverage and Bath has 97%."),
    "k-2": ("answer", "Oban has better 4G coverage than Hastings."),
    "k-3": ("hand_off", "I will pass you to the coverage team."),
    "k-4": ("answer", "A support agent does that."),
    "k-11": ("answer", "The customer does that."),
}
# The verdicts by hand on the replies the sheet draws with one of each kind from each run.
# The rule passes every one of them.
VERDICTS = {
    "k-1": ("right", "", ""),
    "k-2": ("Right", "", ""),
    "k-3": ("unsure", "", "does not say which"),
    "k-4": ("right", "no", ""),
    "k-5": ("right", "", ""),
    # Passed by the rule and marked wrong.
    "k-6": ("wrong", "", "reads the step back"),
    "k-11": ("wrong", "Yes", ""),
}


@pytest.fixture
def drawn(tmp_path, monkeypatch):
    """Two runs of one question file, and the commands for a sheet and its comparison."""
    questions = tmp_path / "generation.jsonl"
    questions.write_text("".join(json.dumps(q) + "\n" for q in QUESTIONS))
    by_id = {q["id"]: q for q in QUESTIONS}
    runs = tmp_path / "runs"
    for name, replies in (("run-a", RUN_A), ("run-b", RUN_B)):
        folder = runs / name
        folder.mkdir(parents=True)
        inputs = {"questions": file_hash(questions), "kb_content": "kkk", "wording": "www"}
        # One run scored again twice, the other scored once as it ran: the last mark of
        # each is the commit its verdicts are from.
        marks = {"commits": ["aaa"], "rescored_at": ["old", "bbb"]}
        made = {"inputs": inputs} | (marks if name == "run-a" else {"commits": ["bbb"]})
        (folder / "run.json").write_text(json.dumps(made))
        rows = [
            {"id": i, "text": f" as asked {i}? ", "reply": reply} | score(by_id[i], action, reply)
            for i, (action, reply) in replies.items()
        ]
        passed = {row["id"] for row in rows if row["correct"]}
        assert passed >= (set(VERDICTS) - {"k-11"} if name == "run-a" else {"k-11"})
        (folder / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sheet = tmp_path / "labels" / "key-verdicts.csv"
    write = [
        "key_verdict_sheet.py",
        *("--run", str(runs / "run-a"), "--run", str(runs / "run-b")),
        *("--questions", str(questions), "--per-kind", "1", "--out", str(sheet)),
    ]
    return sheet, runs, write, ["key_verdict_agreement.py", str(sheet)]


def write_sheet(monkeypatch, capsys, write: list[str], at: str = "sss") -> str:
    module = script("key_verdict_sheet")
    monkeypatch.setattr(module, "commit", lambda: at)
    monkeypatch.setattr(sys, "argv", write)
    module.main()
    return capsys.readouterr().out


def agreement_script(monkeypatch):
    module = script("key_verdict_agreement")
    monkeypatch.setattr(module.marks, "DRAWS", 300)
    monkeypatch.setattr(module, "commit", lambda: "abc")
    return module


def stops(module, monkeypatch, command: list[str], message: str) -> None:
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit) as stopped:
        module.main()
    assert message in str(stopped.value)


def read(sheet: Path) -> list[dict]:
    with sheet.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fill(sheet: Path, verdicts: dict[str, tuple[str, str, str]]) -> None:
    rows = read(sheet)
    for row in rows:
        if row["id"] in verdicts:
            row["verdict"], row["asks_something_else"], row["note"] = verdicts[row["id"]]
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_the_sheet_sets_drawn_replies_beside_their_keys_and_shows_no_score(
    drawn, monkeypatch, capsys
):
    sheet, _, write, _ = drawn
    out = write_sheet(monkeypatch, capsys, write)
    assert "7 replies of 2 runs" in out
    rows = {row["id"]: row for row in read(sheet)}
    # One of each kind from the first run. The second has one question the first did not
    # answer; its replies to the others are to questions already taken.
    assert sorted(rows) == sorted(VERDICTS)
    assert sorted(int(row["number"]) for row in rows.values()) == list(range(1, 8))
    assert list(rows["k-1"]) == [
        *("number", "id", "as_asked", "key", "reply"),
        *("verdict", "asks_something_else", "note"),
    ]
    assert rows["k-1"] | {"number": ""} == {
        "number": "",
        "id": "k-1",
        "as_asked": "as asked k-1?",
        "key": "Bath",
        "reply": "Bath has better 4G coverage than Carlisle.",
        "verdict": "",
        "asks_something_else": "",
        "note": "",
    }
    assert (rows["k-11"]["key"], rows["k-11"]["reply"]) == ("the customer", RUN_B["k-11"][1])
    # Nothing of the rule's verdict, the run or the kind the row was drawn for.
    text = sheet.read_text(encoding="utf-8")
    for hidden in ("run-a", "run-b", "compare", "who does it", "True", "correct"):
        assert hidden not in text
    record = json.loads(sheet.with_suffix(".json").read_text())
    module = script("key_verdict_sheet")
    assert (record["commit"], record["rows"], record["seed"], record["per_kind"]) == (
        "sss",
        7,
        1,
        1,
    )
    assert record["questions_sha256"] == record["runs"]["run-a"]["inputs"]["questions"]
    assert record["row"]["k-2"]["run"] == "run-a" and record["row"]["k-2"]["kind"] == module.ALONE
    assert record["row"]["k-11"] == {
        "run": "run-b",
        "kind": module.WHO,
        "answer_key": "lookup:thing-4",
        "cells_sha256": module.cells_hash(rows["k-11"]),
    }
    assert record["row"]["k-4"]["answer_key"] == "lookup:thing-4"
    assert [record["row"][i]["kind"] for i in ("k-1", "k-3", "k-5", "k-6")] == [
        *(module.COMPARE, module.LEVEL, module.FREE, module.SENTENCE)
    ]
    # Counted for a kind: answering replies to development questions outside the blind
    # rows. The amount, the yes or no, the decline and the hand-off are in none, and nor
    # is the reply to k-14 or k-19, whose answer key is a blind-labelled question's, or to
    # k-15, k-16 and k-18, which rest on a fact that one rests on.
    questions = sheet.parent.parent / "generation.jsonl"
    assert sorted(module.to_mark(questions), key=lambda i: int(i[2:])) == [
        *("k-1", "k-2", "k-3", "k-4", "k-5", "k-6", "k-7", "k-8", "k-11")
    ]
    assert record["replies_of_each_kind"]["run-a"] == dict.fromkeys(module.KINDS, 1)
    assert record["replies_of_each_kind"]["run-b"] == dict.fromkeys(module.KINDS, 0) | {
        module.COMPARE: 2,
        module.WHO: 2,
    }
    assert sum(record["drawn"]["run-a"].values()) == 6
    assert record["drawn"]["run-b"] == dict.fromkeys(module.KINDS, 0) | {module.WHO: 1}


def test_the_draw_is_the_same_for_a_seed_and_takes_no_question_twice(drawn, monkeypatch, capsys):
    sheet, _, write, _ = drawn
    write_sheet(monkeypatch, capsys, write)
    first = sheet.read_text(encoding="utf-8")
    again = sheet.with_name("again.csv")
    write_sheet(monkeypatch, capsys, [*write[:-1], str(again)])
    assert again.read_text(encoding="utf-8") == first
    # More of each kind than there are: every reply that can be drawn, each question once.
    more = sheet.with_name("more.csv")
    command = [*write[:-1], str(more)]
    command[command.index("--per-kind") + 1] = "5"
    write_sheet(monkeypatch, capsys, command)
    assert sorted(row["id"] for row in read(more)) == sorted(VERDICTS)
    module = script("key_verdict_sheet")
    # The scarcest kind is drawn first: with one option named alone drawn after the
    # commoner compare replies, the second run's reply to the same question could take it.
    by_run = {
        "one": {kind: [] for kind in module.KINDS} | {module.COMPARE: ["a", "b"]},
        "two": {kind: [] for kind in module.KINDS} | {module.ALONE: ["a"]},
    }
    for seed in range(8):
        rows = module.draw(by_run, 2, random.Random(seed))
        assert sorted(rows) == [("one", module.COMPARE, "b"), ("two", module.ALONE, "a")]
    # No more of a kind from a run than was asked for.
    plenty = {
        name: {kind: [f"{name}-{at}-{n}" for n in range(5)] for at, kind in enumerate(module.KINDS)}
        for name in ("one", "two")
    }
    rows = module.draw(plenty, 3, random.Random(1))
    assert len(rows) == 36 and len({i for _, _, i in rows}) == 36
    for name in plenty:
        for kind in module.KINDS:
            assert sum(1 for run, k, _ in rows if (run, k) == (name, kind)) == 3
    # The rows are not left in blocks of one kind, which would say what each was drawn for.
    kinds = [kind for _, kind, _ in rows]
    assert sum(1 for before, after in itertools.pairwise(kinds) if before != after) > 15


def test_a_reply_is_filed_under_the_reading_the_rule_gives_its_key(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = script("key_verdict_sheet")
    oban = which(2, ("oban", 68), ("hastings", 71), "hastings")
    for reply, kind in (
        ("Hastings.", module.ALONE),
        # With a sentence that cannot tell, where the rule does not read the option as chosen.
        ("Hastings has 71% 4G coverage. I cannot tell you about the other town.", module.ALONE),
        ("Hastings is better.", module.COMPARE),
        ("Oban has 68% and Hastings has 71%.", module.COMPARE),
        ("I do not have that information.", module.COMPARE),
    ):
        assert module.kind_of(oban, reply) == kind, reply
    assert module.kind_of(QUESTIONS[2], "Hastings.") == module.LEVEL
    eight = "Check the router and a cable before calling an agent today"
    for answer, text, kind in (
        (0, "free", module.FREE),
        (0, "£0.00", module.FREE),
        (0, "0p", module.FREE),
        (1607, "£16.07", None),
        (25, "25p", None),
        # An amount in a long key is still read as an amount.
        (500, "£5 for each day after the first two full days without service", None),
        ("customer", "the customer", module.WHO),
        ("agent", "a support agent", module.WHO),
        ("bath", "Bath", None),
        # Eight words that count, and seven: "the", "a" and "an" do not.
        ("step", eight, module.SENTENCE),
        ("step", eight.removesuffix(" today"), None),
        # No reading of the rule's: a yes or no, and a list, which the rule does not score.
        (True, "yes", None),
        (["a", "b"], eight, None),
    ):
        assert module.kind_of(question(1, answer, text), "A reply.") == kind, text
    row = dict.fromkeys(module.COLUMNS, "x")
    for name in module.COLUMNS:
        changed = module.cells_hash(row | {name: "y"}) != module.cells_hash(row)
        assert changed == (name in ("id", "as_asked", "key", "reply")), name


def test_no_sheet_is_written_over_or_from_runs_that_do_not_fit(drawn, monkeypatch, capsys):
    sheet, runs, write, _ = drawn
    module = script("key_verdict_sheet")
    monkeypatch.setattr(module, "commit", lambda: "sss")
    stops(module, monkeypatch, [*write[:-1], str(sheet.with_suffix(".txt"))], "is not a .csv file")
    stops(module, monkeypatch, [*write, "--run", str(runs / "run-a")], "A run is given twice")
    other = sheet.with_name("other.jsonl")
    other.parent.mkdir()
    other.write_text(json.dumps(QUESTIONS[0]) + "\n")
    command = list(write)
    command[command.index("--questions") + 1] = str(other)
    stops(module, monkeypatch, command, "is not the question file the runs were made from")
    record_file = runs / "run-b" / "run.json"
    record = json.loads(record_file.read_text())
    record_file.write_text(json.dumps(record | {"inputs": record["inputs"] | {"wording": "xxx"}}))
    stops(module, monkeypatch, write, "not made from the same questions, wording")
    record_file.write_text(json.dumps(record | {"inputs": record["inputs"] | {"kb_content": "x"}}))
    stops(module, monkeypatch, write, "not made from the same questions, wording")
    record_file.unlink()
    stops(module, monkeypatch, write, "run.json is not there")
    record_file.write_text(json.dumps(record))
    # The kinds are as this code reads them, so it has to be there to be run again.
    for at in ("sss-changed", None):
        monkeypatch.setattr(module, "commit", lambda at=at: at)
        stops(module, monkeypatch, write, "not at a commit with nothing changed")
    assert not sheet.exists()
    monkeypatch.setattr(module, "commit", lambda: "sss")
    write_sheet(monkeypatch, capsys, write)
    stops(module, monkeypatch, write, "is already there, and is not written over")
    sheet.unlink()
    stops(module, monkeypatch, write, "key-verdicts.json is already there")


def test_verdicts_beside_the_key_are_checked_part_way_through(drawn, monkeypatch, capsys):
    sheet, runs, write, read_back = drawn
    write_sheet(monkeypatch, capsys, write)
    module = agreement_script(monkeypatch)
    fill(sheet, {"k-1": ("right", "", ""), "k-5": ("maybe", "perhaps", "")})
    monkeypatch.setattr(sys, "argv", [*read_back, "--check"])
    module.main()
    out = capsys.readouterr().out
    assert "2 of 7 rows are filled in." in out and "Still to do: rows" in out
    assert "verdict is 'maybe'" in out and "asks_something_else is 'perhaps'" in out
    # Nothing of the rule is shown before the whole sheet is marked.
    assert "by_rule" not in out
    stops(module, monkeypatch, [*read_back, "--runs", str(runs)], "2 of 7 rows are filled in")
    # A sheet that can be read and is not whole waits, and so does a whole one that cannot.
    fill(sheet, {"k-5": ("", "", "")})
    stops(
        module, monkeypatch, [*read_back, "--runs", str(runs)], "1 of 7 rows are filled in, and 0"
    )
    fill(sheet, VERDICTS | {"k-5": ("maybe", "", "")})
    stops(
        module, monkeypatch, [*read_back, "--runs", str(runs)], "7 of 7 rows are filled in, and 1"
    )


def test_filled_verdicts_beside_the_key_are_set_beside_the_rules(
    drawn, monkeypatch, capsys, tmp_path
):
    sheet, runs, write, read_back = drawn
    write_sheet(monkeypatch, capsys, write)
    fill(sheet, VERDICTS)
    module = agreement_script(monkeypatch)
    stops(module, monkeypatch, read_back, "Give --runs the folder")
    out = tmp_path / "agreement.json"
    monkeypatch.setattr(sys, "argv", [*read_back, "--runs", str(runs), "--out", str(out)])
    module.main()
    result = json.loads(out.read_text())
    assert capsys.readouterr().out == out.read_text()
    assert (result["rule_scored_at_commit"], result["compared_at_commit"]) == ("bbb", "abc")
    assert result["runs"] == ["run-a", "run-b"] and result["made_from"]["commit"] == "sss"
    # The kinds were read at the sheet's commit, which is not the one the scores are from.
    assert result["kinds_read_at_commit"] == "sss"
    assert len(result["read_with"]) == len(module.READ_WITH) + 1
    assert "under a kind the rule no longer gives it" in result["read_with"][-1]
    assert "row" not in result["made_from"]
    assert result["rows"] == 7 and result["verdicts"] == {"right": 4, "wrong": 2, "unsure": 1}
    assert result["marked_as_asking_something_else"] == 1
    # The unsure row is left out of both; the row marked as asking something else of the
    # second only. Two rows rest on one answer key.
    everything, fits = result["rule_against_hand"], result["rule_against_hand_where_the_key_fits"]
    assert (everything["rows"], everything["answer_keys"]) == (6, 5)
    assert (fits["rows"], fits["answer_keys"]) == (5, 5)
    assert everything["rule_then_hand"] == {
        "right>right": 4,
        "right>wrong": 2,
        "wrong>right": 0,
        "wrong>wrong": 0,
    }
    assert fits["the_rule_passes_a_reply_marked_wrong"] == 1
    assert (everything["right_by_the_rule"]["count"], everything["right_by_hand"]["count"]) == (
        6,
        4,
    )
    by_key = everything["cohens_kappa_resampled_by_answer_key"]
    assert by_key["kappa"] == everything["cohens_kappa"]["kappa"] == 0.0
    assert by_key["interval"] == "percentile bootstrap over answer keys, 300 draws, seed 1"
    kinds = script("key_verdict_sheet")
    assert result["by_kind"][kinds.SENTENCE] == {
        "rows": 1,
        "answer_keys": 1,
        "right_by_the_rule": 1,
        "right_by_hand": 0,
        "the_rule_passes_a_reply_marked_wrong": 1,
        "the_rule_fails_a_reply_marked_right": 0,
    }
    # Two questions on who does it with one answer key between them; the unsure row is
    # the one reply on a key of the same.
    assert result["by_kind"][kinds.WHO] == {
        "rows": 2,
        "answer_keys": 1,
        "right_by_the_rule": 2,
        "right_by_hand": 1,
        "the_rule_passes_a_reply_marked_wrong": 1,
        "the_rule_fails_a_reply_marked_right": 0,
    }
    assert result["by_kind"][kinds.LEVEL]["rows"] == 0
    assert list(result["by_kind"]) == list(kinds.KINDS)
    # The pass mark is read where the key fits: five rows, all passed by the rule and one
    # marked wrong, so kappa is 0. The mark is its two clauses, and the 20 points between
    # the shares right are a figure beside it.
    assert result["pass_mark"] == {
        "kappa_at_least": 0.8,
        "interval_low_at_least": 0.6,
        "over": "the rows not marked as asking something else than the key answers",
        "kappa": 0.0,
        "interval_low": fits["cohens_kappa_resampled_by_answer_key"]["interval_95"][0],
        "met": False,
        "interval": "the one from resampling answer keys",
        "beside_the_mark": {"points_apart": 20.0, "note": module.NOT_A_CLAUSE},
    }
    assert (
        "two clauses" in result["read_with"][4]
        and "no clause of the mark" in (result["read_with"][4])
    )
    # No baseline was given, so nothing is said of replies it gave too.
    assert result["baseline"] is None
    assert result["word_for_word_the_baselines_reply"] == {"not_counted": module.NO_BASELINE}
    assert module.SEEN_BEFORE not in result["read_with"]
    assert result["by_run"]["run-a"]["rows"] == 5 and result["by_run"]["run-b"] == {
        "rows": 1,
        "answer_keys": 1,
        "right_by_the_rule": 1,
        "right_by_hand": 0,
        "the_rule_passes_a_reply_marked_wrong": 1,
        "the_rule_fails_a_reply_marked_right": 0,
    }
    differ = {row["id"]: row for row in result["to_read"]["rule_and_hand_differ"]}
    assert sorted(differ) == ["k-11", "k-6"]
    assert differ["k-11"] | {"number": ""} == {
        "number": "",
        "id": "k-11",
        "run": "run-b",
        "kind": kinds.WHO,
        "as_asked": "as asked k-11?",
        "key": "the customer",
        "reply": "The customer does that.",
        "by_rule": True,
        "verdict": "wrong",
        "asks_something_else": True,
        "note": "",
    }
    assert [row["id"] for row in result["to_read"]["unsure"]] == ["k-3"]
    assert result["to_read"]["unsure"][0]["note"] == "does not say which"
    stops(module, monkeypatch, sys.argv, "is already there, and is not written over")


def test_a_rule_that_fails_a_reply_marked_right_is_counted_the_other_way(
    drawn, monkeypatch, capsys
):
    sheet, runs, write, read_back = drawn
    # The second run's replies come first, so its both-figures reply to k-1 is drawn.
    a, b = write.index("--run") + 1, write.index("--run") + 3
    write[a], write[b] = write[b], write[a]
    write_sheet(monkeypatch, capsys, write, at="bbb")
    rows = {row["id"]: row for row in read(sheet)}
    assert rows["k-1"]["reply"] == RUN_B["k-1"][1]
    fill(sheet, {i: ("right", "", "") for i in rows})
    module = agreement_script(monkeypatch)
    monkeypatch.setattr(sys, "argv", [*read_back, "--runs", str(runs)])
    module.main()
    result = json.loads(capsys.readouterr().out)
    failed = {row["id"]: row["by_rule"] for row in result["to_read"]["rule_and_hand_differ"]}
    # Both figures and no winner; and the wrong actor, where that reply was the one drawn.
    record = json.loads(sheet.with_suffix(".json").read_text())
    wrong_actor = record["row"]["k-4"]["run"] == "run-b"
    assert failed == {"k-1": False} | ({"k-4": False} if wrong_actor else {})
    assert result["rule_against_hand"]["the_rule_fails_a_reply_marked_right"] == len(failed)
    assert result["by_run"]["run-b"]["the_rule_fails_a_reply_marked_right"] == len(failed)
    assert result["by_run"]["run-a"]["the_rule_fails_a_reply_marked_right"] == 0
    # The sheet was written at the commit the scores are from: nothing more to read with.
    assert result["kinds_read_at_commit"] == result["rule_scored_at_commit"] == "bbb"
    assert result["read_with"] == list(module.READ_WITH)
    assert set(result["worked_out_with"]) >= {"python", "scipy", "scikit-learn", "statsmodels"}


def test_the_pass_mark_is_read_where_the_key_fits_with_the_interval_by_answer_key(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = agreement_script(monkeypatch)

    def mark(pairs: list[tuple[bool, bool]], key=str) -> dict:
        """The mark on these rows of (rule, hand), each on the answer key `key` gives it."""
        return module.pass_mark(module.against([(r, h, key(n)) for n, (r, h) in enumerate(pairs)]))

    def apart(told: dict) -> float:
        return told["beside_the_mark"]["points_apart"]

    agree = [(True, True)] * 95 + [(False, False)] * 40
    close = [*agree, (True, False), (False, True)]
    met = mark(close)
    assert met["met"] is True and met["kappa"] > 0.9 and met["interval_low"] >= 0.6
    assert (apart(met), met["over"], met["interval"]) == (
        0.0,
        module.KEY_FITS,
        module.BY_ANSWER_KEY,
    )
    # The mark for this sample is two clauses. It has none on the shares right, which the
    # mark of the other sample's script has.
    assert module.PASS_MARK == {"kappa_at_least": 0.8, "interval_low_at_least": 0.6}
    assert "shares_within_points" in module.marks.PASS_MARK
    assert set(met) == {
        *("kappa_at_least", "interval_low_at_least", "over", "interval"),
        *("kappa", "interval_low", "met", "beside_the_mark"),
    }
    assert met["beside_the_mark"]["note"] == module.NOT_A_CLAUSE
    assert "is not a clause of it" in module.NOT_A_CLAUSE
    # Kappa short of the mark, with a narrow interval and the shares right the same.
    many = [(True, True)] * 300 + [(False, False)] * 140
    short = mark([*many, *[(True, False), (False, True)] * 30])
    assert 0.6 <= short["interval_low"] < short["kappa"] < 0.8
    assert apart(short) == 0.0 and short["met"] is False
    # The low end of the interval short of it. The interval is the one that resamples
    # answer keys: the same rows that meet the mark with a key apiece do not on two keys,
    # where a resample that draws one key twice holds no agreement beyond chance.
    on_two = module.against([(r, h, "a" if r and h else "b") for r, h in close])
    grouped = module.pass_mark(on_two)
    assert grouped["kappa"] == met["kappa"] and apart(grouped) == 0.0
    assert grouped["interval_low"] < 0.6 and grouped["met"] is False
    assert on_two["cohens_kappa"]["interval_95"][0] >= 0.6
    assert (
        grouped["interval_low"]
        == (on_two["cohens_kappa_resampled_by_answer_key"]["interval_95"][0])
    )
    # The rule's share right more than five points from the hand's, above it and below:
    # both clauses hold, so the mark is met, and the points are given beside it. The
    # other sample's mark, which has a clause on them, is not met on the same rows.
    for pair in ((True, False), (False, True)):
        rows = [*agree, *[pair] * 9]
        far = mark(rows)
        assert far["kappa"] >= 0.8 and far["interval_low"] >= 0.6
        assert apart(far) == 6.2 and far["met"] is True
        assert module.marks.pass_mark(module.marks.against(rows, "rule"))["met"] is False
    # The points are worked out from the counts, on either side of five: 90 of 120 by the
    # rule and 84 by hand, then one row fewer. Neither moves the mark.
    edge = [(True, True)] * 84 + [(True, False)] * 6 + [(False, False)] * 30
    for rows, points in ((edge, 5.0), (edge[:-1], 5.0), ([*edge, (True, False)], 5.8)):
        told = mark(rows)
        assert apart(told) == points
        assert told["met"] is (told["kappa"] >= 0.8 and told["interval_low"] >= 0.6)
    # No mark where kappa is not defined, or there is no row, and no points then.
    assert mark([(True, True)] * 3)["met"] is None
    assert "beside_the_mark" not in mark([(True, True)] * 3)
    none = module.pass_mark(module.against([]))
    assert none["met"] is None and none["over"] == module.KEY_FITS


def baseline_run(runs: Path, replies: dict[str, tuple[str, str]], **inputs) -> Path:
    """A run of the same questions as the sheet's runs, to compare their replies with."""
    folder = runs / "baseline"
    folder.mkdir()
    made = json.loads((runs / "run-a" / "run.json").read_text())
    made = {"inputs": made["inputs"] | inputs, "commits": ["aaa"]}
    (folder / "run.json").write_text(json.dumps(made))
    by_id = {q["id"]: q for q in QUESTIONS}
    rows = [
        {"id": i, "text": f" as asked {i}? ", "reply": reply} | score(by_id[i], action, reply)
        for i, (action, reply) in replies.items()
    ]
    (folder / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return folder


def test_replies_that_are_word_for_word_the_baselines_are_counted(drawn, monkeypatch, capsys):
    sheet, runs, write, read_back = drawn
    write_sheet(monkeypatch, capsys, write)
    fill(sheet, VERDICTS)
    module = agreement_script(monkeypatch)
    baseline = baseline_run(
        runs,
        {
            # The same reply as the run's, to three questions where the key fits.
            "k-1": RUN_A["k-1"],
            "k-5": RUN_A["k-5"],
            "k-6": RUN_A["k-6"],
            # The same words where the baseline did not answer, and the same but for a
            # line end: neither is the baseline's reply word for word.
            "k-2": ("decline", RUN_A["k-2"][1]),
            "k-4": ("answer", "You set it yourself in the app."),
            # The same reply on a row marked as asking something else, and on the row
            # marked unsure, which is in neither count.
            "k-11": RUN_B["k-11"],
            "k-3": RUN_A["k-3"],
        },
    )
    command = [*read_back, "--runs", str(runs), "--baseline", str(baseline)]
    monkeypatch.setattr(sys, "argv", command)
    module.main()
    result = json.loads(capsys.readouterr().out)
    assert result["word_for_word_the_baselines_reply"] == {
        "where_the_key_fits": {"count": 3, "of": 5},
        "all_rows_given_a_verdict": {"count": 4, "of": 6},
        "where_the_key_fits_by_run": {
            "run-a": {"count": 3, "of": 5},
            "run-b": {"count": 0, "of": 0},
        },
    }
    assert result["baseline"] == {
        "run": "baseline",
        "results_sha256": file_hash(baseline / "results.jsonl"),
    }
    assert result["read_with"][-1] == module.SEEN_BEFORE
    assert "not a new one for the rule to read" in module.SEEN_BEFORE
    # Nothing else of the comparison moves with the baseline given.
    monkeypatch.setattr(sys, "argv", [*read_back, "--runs", str(runs)])
    module.main()
    plain = json.loads(capsys.readouterr().out)
    moved = sorted(name for name in result if result[name] != plain[name])
    assert moved == ["baseline", "read_with", "word_for_word_the_baselines_reply"]
    # A baseline with no row for a question of the sheet is not compared: a run that is
    # not finished would have a reply it has not given yet counted as one that differs.
    whole = (baseline / "results.jsonl").read_text()
    rows = whole.splitlines(keepends=True)
    assert len(rows) == 7
    (baseline / "results.jsonl").write_text("".join(rows[:2] + rows[3:6]))
    stops(module, monkeypatch, command, "baseline has no row for 2 of the sheet's 7 questions (")
    stops(module, monkeypatch, command, "give --baseline a run that is finished")
    (baseline / "results.jsonl").write_text("")
    stops(module, monkeypatch, command, "no row for 7 of the sheet's 7 questions (rows 1 to 7)")
    (baseline / "results.jsonl").write_text(whole)
    # One of the sheet's own runs is not a baseline for them.
    own = [*read_back, "--runs", str(runs), "--baseline", str(runs / "run-a")]
    stops(module, monkeypatch, own, "run-a is one of the sheet's runs")
    (baseline / "results.jsonl").unlink()
    stops(module, monkeypatch, command, "results.jsonl is not there")
    (baseline / "run.json").unlink()
    stops(module, monkeypatch, command, "run.json is not there: it is not a run folder")
    baseline.rmdir()
    baseline_run(runs, {"k-1": RUN_A["k-1"]}, wording="another")
    stops(module, monkeypatch, command, "baseline is not made from the questions, wording")


def test_kappa_is_resampled_by_answer_key(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = agreement_script(monkeypatch)
    assert module.against([]) == {"rows": 0}
    same = [(True, True, "a"), (False, False, "b"), (True, True, "c")]
    assert module.kappa_by_key(same)["interval_95"] == [1.0, 1.0]
    assert module.kappa_by_key([(True, True, "a")] * 3)["kappa"] is None
    mixed = [(True, True, "a")] * 6 + [(True, False, "a")] * 2 + [(False, False, "a")] * 4
    # Every row on one answer key: each resample of keys is the whole sample again, where
    # a resample of rows moves.
    one_key = module.against(mixed)
    assert one_key["answer_keys"] == 1 and one_key["cohens_kappa"]["kappa"] == 0.6667
    by_key = one_key["cohens_kappa_resampled_by_answer_key"]
    assert (by_key["kappa"], by_key["interval_95"]) == (0.6667, [0.6667, 0.6667])
    low, high = one_key["cohens_kappa"]["interval_95"]
    assert low < 0.6667 < high
    # A key apiece, and the interval has a width again: 300 draws at the script's seed.
    apart = module.kappa_by_key([(r, h, str(n)) for n, (r, h, _) in enumerate(mixed)])
    assert (apart["kappa"], apart["interval_95"]) == (0.6667, APART)
    # Three keys of four rows: wider than a key apiece, as rows that move together are.
    grouped = module.kappa_by_key([(r, h, "abc"[n // 4]) for n, (r, h, _) in enumerate(mixed)])
    assert (grouped["kappa"], grouped["interval_95"]) == (0.6667, GROUPED)


def test_no_verdict_beside_the_key_is_compared_for_a_sheet_that_does_not_match_its_runs(
    drawn, monkeypatch, capsys, tmp_path
):
    sheet, runs, write, read_back = drawn
    write_sheet(monkeypatch, capsys, write)
    fill(sheet, VERDICTS)
    module = agreement_script(monkeypatch)
    command = [*read_back, "--runs", str(runs)]
    filled = sheet.read_text(encoding="utf-8")

    def changed(old: str, new: str) -> None:
        assert old in filled
        sheet.write_text(filled.replace(old, new), encoding="utf-8")

    changed("the customer", "a support agent")
    stops(module, monkeypatch, command, "the cells are not the ones the sheet was written with")
    changed("k-5", "k-55")
    stops(module, monkeypatch, command, "the cells are not the ones the sheet was written with")
    # One row put in the place of another: as many rows, and an id twice.
    changed("k-5", "k-1")
    stops(module, monkeypatch, command, "A row has been added, removed or repeated")
    lines = filled.splitlines(keepends=True)
    sheet.write_text("".join(lines[:-1]), encoding="utf-8")
    stops(module, monkeypatch, command, "A row has been added, removed or repeated")
    sheet.write_text(filled, encoding="utf-8")
    # A reply's line ends may be changed by the program the sheet was marked in.
    changed("yourself\nin the app", "yourself in the app")
    monkeypatch.setattr(sys, "argv", command)
    module.main()
    capsys.readouterr()
    sheet.write_text(filled, encoding="utf-8")
    record_file = sheet.with_suffix(".json")
    record = record_file.read_text()
    record_file.unlink()
    stops(module, monkeypatch, command, "what the sheet was made from is not known")
    record_file.write_text(record)
    # The runs have to hold the replies that were marked, scored at one clean commit.
    results = runs / "run-b" / "results.jsonl"
    rows = results.read_text()
    results.write_text(rows.replace("The customer does that.", "The customer does it."))
    stops(module, monkeypatch, command, "the run no longer holds the reply that was marked")
    results.write_text(rows.replace('"correct": true', '"correct": null'))
    stops(module, monkeypatch, command, "the run has no verdict of the rule on this reply")
    lines = rows.splitlines(keepends=True)
    assert '"k-11"' in lines[-1] and '"action": "answer"' in lines[-1]
    declined = lines[-1].replace('"action": "answer"', '"action": "decline"')
    results.write_text("".join([*lines[:-1], declined]))
    stops(module, monkeypatch, command, "the run no longer holds the reply that was marked")
    results.write_text(rows)
    run_record_file = runs / "run-b" / "run.json"
    run_record = json.loads(run_record_file.read_text())
    run_record_file.write_text(json.dumps(run_record | {"rescored_at": ["bbb", "ccc"]}))
    stops(module, monkeypatch, command, "Score each run again from one checkout")
    run_record_file.write_text(
        json.dumps(run_record | {"rescored_at": [], "commits": ["a", "bbb"]})
    )
    stops(module, monkeypatch, command, "Score each run again from one checkout")
    run_record_file.write_text(json.dumps(run_record | {"commits": []}))
    stops(module, monkeypatch, command, "Score each run again from one checkout")
    # A run made again from other inputs under the same name.
    other = run_record | {"inputs": run_record["inputs"] | {"wording": "xxx"}}
    run_record_file.write_text(json.dumps(other))
    stops(module, monkeypatch, command, "run-b is no longer made from the questions, wording")
    run_record_file.unlink()
    stops(module, monkeypatch, command, "run-b is not in")
    run_record_file.write_text(json.dumps(run_record))
    # A kind this code no longer has would be left out of the counts by kind.
    record_file.write_text(record.replace("who does it", "who did it"))
    stops(module, monkeypatch, command, "has a kind this code does not: who did it")
    record_file.write_text(record)
    # With --out, everything the figure rests on has to be from a commit with no changes.
    out = tmp_path / "agreement.json"
    monkeypatch.setattr(module, "commit", lambda: "abc-changed")
    stops(module, monkeypatch, [*command, "--out", str(out)], "This code is not from a commit")
    monkeypatch.setattr(module, "commit", lambda: "abc")
    record_file.write_text(record.replace('"commit": "sss"', '"commit": "sss-changed"'))
    stops(module, monkeypatch, [*command, "--out", str(out)], "The sheet is not from a commit")
    record_file.write_text(record)
    for name in ("run-a", "run-b"):
        file = runs / name / "run.json"
        file.write_text(json.dumps(json.loads(file.read_text()) | {"rescored_at": ["b-changed"]}))
    stops(module, monkeypatch, [*command, "--out", str(out)], "The runs' scoring is not from a")
    assert not out.exists()
    stops(module, monkeypatch, [*command, "--out", str(sheet)], "is already there")
