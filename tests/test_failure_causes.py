"""The sheet of causes for replies marked wrong by hand, and their counts."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from chihozhwagroup.provenance import file_hash

SCRIPTS = Path(__file__).parent.parent / "scripts"
OLD, OLDER, NEW = "docs/old.md", "docs/older.md", "docs/new.md"
# id: verdict, right action, reply action, facts shown, documents shown, same question.
ROWS = {
    "v-1": ("right", "answer", "answer", True, [NEW], True),
    "v-2": ("wrong", "answer", "hand_off", False, [NEW], True),
    "v-3": ("wrong", "answer", "answer", True, [OLD, NEW], True),
    "v-4": ("wrong", "decline", "hand_off", None, [NEW], True),
    "v-5": ("wrong", "decline", "answer", True, [NEW], False),
    "v-6": ("Wrong", "answer", "decline", True, [NEW], False),
    "v-7": ("unsure", "answer", "answer", False, [OLD], True),
    "v-8": ("wrong", "decline", "answer", None, [OLD, OLDER], True),
    "v-9": ("wrong", "answer", "answer", True, [NEW, NEW], False),
    "v-10": ("wrong", "hand_off", "decline", None, [NEW], True),
    "v-11": ("wrong", "answer", "answer", False, [NEW], False),
    "v-12": ("wrong", "answer", "decline", False, [NEW], True),
    "v-13": ("wrong", "answer", "none", False, [NEW], True),
}
CAUSES = {
    "v-2": {"cause": "missed-handed-off"},
    "v-3": {"cause": "Out of date value"},
    "v-4": {"cause": "handed-off-a-decline"},
    "v-5": {"cause": "question-changed", "cause_note": "asks about another town"},
    "v-6": {"cause": "shown-not-answered"},
    "v-8": {"cause": "answered-a-decline"},
    "v-9": {"cause": "shown-misread"},
    "v-10": {"cause": "not-handed-off"},
    "v-11": {"cause": "missed-answered"},
    "v-12": {"cause": "missed-declined"},
    "v-13": {"cause": "other", "cause_note": "the reply could not be read"},
}
WRONG = list(CAUSES)


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fill(sheet: Path, cells: dict[str, dict]) -> None:
    """Write cells into a sheet, as a person would in a spreadsheet."""
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    # With a byte-order mark, as a spreadsheet program may save it.
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(row | cells.get(row["id"], {}) for row in rows)


def results_of(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines()]


def rewrite(run: Path, change) -> None:
    rows = results_of(run)
    for row in rows:
        change(row)
    (run / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def marked(tmp_path, monkeypatch):
    """A filled verdict sheet with its record, its run, a kb manifest, and the command."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sheets = script("verdict_sheet")
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "manifest.jsonl").write_text(
        "".join(
            json.dumps({"path": path, "status": status}) + "\n"
            for path, status in ((OLD, "stale"), (OLDER, "stale"), (NEW, "current"))
        )
    )
    run = tmp_path / "run-one"
    run.mkdir()
    results, rows = [], []
    for number, (i, (verdict, right, reply, shown, documents, _)) in enumerate(ROWS.items(), 1):
        said = "reply 2\nmore  words" if i == "v-2" else f"reply {number}"
        results.append(
            {"id": i, "action": reply, "reply": said, "retrieved": documents}
            | ({} if shown is None else {"all_needs_retrieved": shown})
        )
        rows.append(
            {
                "number": str(number),
                "id": i,
                "as_asked": f"question {number}?",
                "right_action": right,
                "right_answer": f"answer {number}" if right == "answer" else "",
                "reply_action": reply,
                "reply": said.replace("\n", "\r\n").replace("  ", " "),
                "verdict": verdict,
                "note": f"note {number}" if verdict.lower() == "wrong" else "",
            }
        )
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (run / "run.json").write_text("{}")
    verdicts = tmp_path / "verdicts.csv"
    with verdicts.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sheets.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    record = {
        "run": "run-one",
        "rows": len(rows),
        "labels_made_from": {"split": "development"},
        "run_made_from": {"inputs": {"kb": file_hash(kb / "manifest.jsonl")}},
        "cells_sha256": {row["id"]: sheets.cells_hash(row) for row in rows},
        "labels_used": {i: {"action": v[1], "same_question": v[5]} for i, v in ROWS.items()},
    }
    verdicts.with_suffix(".json").write_text(json.dumps(record))
    module = script("failure_causes")
    monkeypatch.setattr(module, "commit", lambda: "abc")
    causes = tmp_path / "causes.csv"
    command = ["failure_causes.py", str(verdicts), "--run", str(run), "--kb", str(kb)]
    return module, verdicts, run, causes, [*command, "--sheet", str(causes)]


def ran(module, monkeypatch, capsys, command: list[str]) -> str:
    monkeypatch.setattr(sys, "argv", command)
    module.main()
    return capsys.readouterr().out


def stops(module, monkeypatch, command: list[str], message: str) -> None:
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit, match=message):
        module.main()


def test_the_sheet_has_a_row_for_each_reply_marked_wrong(marked, monkeypatch, capsys):
    module, _, _, causes, command = marked
    stops(module, monkeypatch, [*command, "--check"], "causes.csv is not there")
    out = [*command, "--out", str(causes.with_name("counts.json"))]
    stops(module, monkeypatch, out, "causes.csv is not there")
    assert "11 replies marked wrong written" in ran(module, monkeypatch, capsys, command)
    with causes.open(encoding="utf-8", newline="") as handle:
        rows = {row["id"]: row for row in csv.DictReader(handle)}
    assert list(rows) == WRONG
    assert tuple(rows["v-2"]) == module.COLUMNS
    assert rows["v-3"] == {
        "number": "3",
        "id": "v-3",
        "as_asked": "question 3?",
        "right_action": "answer",
        "right_answer": "answer 3",
        "reply_action": "answer",
        "reply": "reply 3",
        "verdict_note": "note 3",
        "facts_shown": "yes",
        "out_of_date_shown": "1",
        "cause": "",
        "cause_note": "",
    }
    # Missing facts, a question with no facts to find, and facts all shown.
    assert [rows[i]["facts_shown"] for i in ("v-2", "v-4", "v-6")] == ["no", "", "yes"]
    # Out-of-date copies only, current copies only, and one of each.
    assert [rows[i]["out_of_date_shown"] for i in ("v-8", "v-9", "v-3")] == ["2", "0", "1"]
    # A sheet that is there is read, never written again.
    kept = causes.read_bytes()
    shown = ran(module, monkeypatch, capsys, command)
    assert "0 of 11 rows have a cause." in shown and "Still to do: rows 2 to 13." in shown
    assert causes.read_bytes() == kept


def row(cause: str, **cells) -> dict:
    return {
        "cause": cause,
        "cause_note": "",
        "right_action": "answer",
        "reply_action": "answer",
        "facts_shown": "yes",
        "out_of_date_shown": "0",
    } | cells


MISSED_OFF = {"facts_shown": "no", "reply_action": "hand_off"}
DECLINE = {"right_action": "decline", "facts_shown": ""}
FITS = [
    row("missed-handed-off", **MISSED_OFF),
    row("missed-declined", facts_shown="no", reply_action="decline"),
    row("missed-answered", facts_shown="no"),
    row("shown-not-answered", reply_action="decline"),
    row("shown-not-answered", reply_action="hand_off"),
    row("shown-misread"),
    row("Shown misread"),
    row("out-of-date-value", out_of_date_shown="2", facts_shown="no"),
    row("handed-off-a-decline", **DECLINE, reply_action="hand_off"),
    row("answered-a-decline", **DECLINE),
    row("not-handed-off", right_action="hand_off", reply_action="decline", facts_shown=""),
    row("not-handed-off", right_action="hand_off"),
    row("document-defect", cause_note="the page says both are paid"),
    row("other", cause_note="unreadable", reply_action="none", facts_shown="no"),
]
MISFITS = [
    (row("missed-handed-off", **MISSED_OFF | {"facts_shown": ""}), "needs facts_shown no"),
    (row("missed-handed-off", **MISSED_OFF | {"facts_shown": "yes"}), "needs facts_shown no"),
    (row("missed-handed-off", facts_shown="no", reply_action="decline"), "a reply of hand_off"),
    (row("missed-declined", facts_shown="no"), "a reply of decline"),
    (row("missed-answered", facts_shown=""), "needs facts_shown no"),
    (row("missed-answered", facts_shown="no", reply_action="none"), "a reply of answer"),
    (row("shown-not-answered", facts_shown="no", reply_action="decline"), "facts_shown yes"),
    (row("shown-not-answered", facts_shown="", reply_action="decline"), "facts_shown yes"),
    (row("shown-not-answered"), "a reply that declines or hands off"),
    (row("shown-not-answered", reply_action="none"), "a reply that declines or hands off"),
    (row("shown-misread", facts_shown="no"), "needs facts_shown yes"),
    (row("shown-misread", facts_shown=""), "needs facts_shown yes"),
    (row("shown-misread", reply_action="decline"), "a reply that answers"),
    (row("out-of-date-value"), "needs an out-of-date copy shown"),
    (row("out-of-date-value", out_of_date_shown="1", reply_action="decline"), "that answers"),
    (row("handed-off-a-decline", reply_action="hand_off"), "needs a label of decline"),
    (row("handed-off-a-decline", **DECLINE), "a reply that hands off"),
    (row("answered-a-decline"), "needs a label of decline"),
    (row("answered-a-decline", **DECLINE, reply_action="hand_off"), "a reply that answers"),
    (row("not-handed-off", reply_action="decline"), "needs a label of hand_off"),
    (row("not-handed-off", right_action="hand_off", reply_action="hand_off"), "does not hand"),
    (row("document-defect"), "document-defect needs a cause_note"),
    (row("other"), "other needs a cause_note"),
    (row("the model"), "cause is 'the model', not one of question-changed, document-defect"),
]


def test_each_cause_fits_only_the_rows_it_describes(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = script("failure_causes")
    for fitting in FITS:
        assert module.misfit(fitting, True) is None, fitting
    for unfitting, why in MISFITS:
        assert why in (module.misfit(unfitting, True) or ""), unfitting
    # Only the label says whether another question was asked.
    assert module.misfit(row("question-changed"), False) is None
    assert "marked the form asked as another question" in module.misfit(
        row("question-changed"), True
    )
    # The order is the order of precedence, as the sheet's instructions give it.
    assert list(module.CAUSES) == [
        *("question-changed", "document-defect", "out-of-date-value"),
        *("handed-off-a-decline", "answered-a-decline", "not-handed-off"),
        *("missed-handed-off", "missed-declined", "missed-answered"),
        *("shown-not-answered", "shown-misread", "other"),
    ]
    assert module.CAUSES == {
        "question-changed": "question",
        "document-defect": "documents",
        "out-of-date-value": "model",
        "handed-off-a-decline": "model",
        "answered-a-decline": "model",
        "not-handed-off": "model",
        "missed-handed-off": "search",
        "missed-declined": "search",
        "missed-answered": "search",
        "shown-not-answered": "model",
        "shown-misread": "model",
        "other": "other",
    }


def test_a_cause_that_contradicts_its_row_is_named(marked, monkeypatch, capsys):
    module, _, _, causes, command = marked
    ran(module, monkeypatch, capsys, command)
    fill(causes, CAUSES)
    fill(
        causes,
        {
            "v-2": {"cause": "missed-declined"},
            "v-3": {"cause": "question-changed"},
            "v-4": {"cause": "", "cause_note": "which?"},
            "v-5": {"cause": "handed-off-a-decline"},
        },
    )
    shown = ran(module, monkeypatch, capsys, [*command, "--check"])
    assert "10 of 11 rows have a cause." in shown and "Still to do: rows 4." in shown
    assert "row 2 (v-2): missed-declined needs facts_shown no and a reply of decline" in shown
    assert "row 4 (v-4): there is a note and no cause" in shown
    assert "row 5 (v-5): handed-off-a-decline needs a label of decline and a reply that" in shown
    assert "row 3 (v-3): question-changed needs a label that marked the form asked" in shown
    assert "v-6" not in shown and "Every cause" not in shown
    out = [*command, "--out", str(causes.with_name("counts.json"))]
    stops(module, monkeypatch, out, "10 of 11 rows have a cause, and 4 do not fit their row")
    # Every row has a cause and one does not fit; then every cause fits and one is left.
    mended = {"v-2": CAUSES["v-2"], "v-3": CAUSES["v-3"]}
    fill(causes, mended | {"v-4": CAUSES["v-4"] | {"cause_note": ""}})
    stops(module, monkeypatch, out, "11 of 11 rows have a cause, and 1 do not fit their row")
    fill(causes, {"v-5": {"cause": "", "cause_note": ""}})
    stops(module, monkeypatch, out, "10 of 11 rows have a cause, and 0 do not fit their row")
    assert not causes.with_name("counts.json").exists()
    stops(module, monkeypatch, [*out, "--check"], "Give --check or --out, not both")


def test_the_causes_are_counted_by_cause_and_by_where(marked, monkeypatch, capsys, tmp_path):
    module, verdicts, _, causes, command = marked
    ran(module, monkeypatch, capsys, command)
    # Saved again with other line ends in a reply, as a spreadsheet program may.
    fill(causes, CAUSES | {"v-2": CAUSES["v-2"] | {"reply": "reply 2\nmore words"}})
    assert "Every cause given fits its row." in ran(module, monkeypatch, capsys, command)
    out = tmp_path / "counts.json"
    printed = ran(module, monkeypatch, capsys, [*command, "--out", str(out)])
    result = json.loads(out.read_text())
    assert json.loads(printed) == {k: v for k, v in result.items() if k != "rows"}
    assert (result["verdict_rows"], result["marked_wrong"]) == (13, 11)
    assert result["verdicts_given"] == {"right": 1, "wrong": 11, "unsure": 1}
    assert result["worked_out_with"] == module.labels.versions()
    # Over all 13 verdict rows, by what the run showed: v-1 is right with the facts
    # shown, v-7 unsure without them.
    by_shown = result["marked_wrong_by_facts_shown"]
    assert {name: (found["count"], found["of"]) for name, found in by_shown.items()} == {
        "yes": (4, 5),
        "no": (4, 5),
        "none needed": (3, 3),
    }
    assert by_shown["yes"]["interval"] == "Wilson"
    # v-5, v-6, v-9 and v-11, whatever cause each was given.
    assert result["on_a_rewording_marked_as_another_question"] == 4
    assert (result["sheet"], result["sheet_sha256"]) == ("causes.csv", file_hash(causes))
    assert (result["verdicts"], result["verdicts_sha256"]) == ("verdicts.csv", file_hash(verdicts))
    assert result["kb_sha256"] == file_hash(tmp_path / "kb" / "manifest.jsonl")
    assert (result["run"], result["split"], result["counted_at_commit"]) == (
        "run-one",
        "development",
        "abc",
    )
    assert {name: found["count"] for name, found in result["by_where"].items()} == {
        "question": 1,
        "documents": 0,
        "model": 6,
        "search": 3,
        "other": 1,
    }
    assert result["by_where"]["search"] == {
        "count": 3,
        "of": 11,
        "share": 0.2727,
        "interval_95": [0.0975, 0.5656],
        "interval": "Wilson",
    }
    assert list(result["by_cause"]) == list(module.CAUSES)
    assert result["by_cause"]["out-of-date-value"] == {
        "where": "model",
        "count": 1,
        "of": 11,
        "share": 0.0909,
        "interval_95": [0.0162, 0.3774],
        "interval": "Wilson",
    }
    assert {c: found["where"] for c, found in result["by_cause"].items()} == module.CAUSES
    assert [c for c, found in result["by_cause"].items() if not found["count"]] == [
        "document-defect"
    ]
    assert result["facts_shown_then_reply"] == {
        "no>answer": 1,
        "no>decline": 1,
        "no>hand_off": 1,
        "no>none": 1,
        "none needed>answer": 1,
        "none needed>decline": 1,
        "none needed>hand_off": 1,
        "yes>answer": 3,
        "yes>decline": 1,
    }
    # A cause that rests on the facts shown, of each kind, on a row whose label marked
    # another question. v-5's label did too, and its cause does not rest on the facts.
    assert result["by_facts_though_another_question"] == {"count": 3, "rows": ["6", "9", "11"]}
    assert result["rows"][1] == {
        "number": "3",
        "id": "v-3",
        "cause": "out-of-date-value",
        "note": "",
    }
    assert result["rows"][3]["note"] == "asks about another town"
    assert result["read_with"] == list(module.READ_WITH)
    assert "not the share a better search would recover" in result["read_with"][2]
    assert "where the documents shown let a reader tell" in result["read_with"][3]
    assert "a verdict of unsure counts as not wrong" in result["read_with"][4]
    # Not written over, not over the sheet it reads, and not from changed or unknown code.
    stops(module, monkeypatch, [*command, "--out", str(out)], "is not written over")
    stops(module, monkeypatch, [*command, "--out", str(causes)], "is not written over")
    other = [*command, "--out", str(tmp_path / "other.json")]
    for at in ("abc-changed", None):
        monkeypatch.setattr(module, "commit", lambda at=at: at)
        stops(module, monkeypatch, other, "not a commit with nothing changed")
    assert not (tmp_path / "other.json").exists()


def test_a_held_out_sheet_says_what_its_causes_are_for(marked, monkeypatch, capsys, tmp_path):
    module, verdicts, _, causes, command = marked
    record_file = verdicts.with_suffix(".json")
    record = json.loads(record_file.read_text())
    record_file.write_text(json.dumps(record | {"labels_made_from": {"split": "held_out"}}))
    ran(module, monkeypatch, capsys, command)
    fill(causes, CAUSES)
    out = tmp_path / "counts.json"
    ran(module, monkeypatch, capsys, [*command, "--out", str(out)])
    result = json.loads(out.read_text())
    assert result["split"] == "held_out" and result["read_with"][-1] == module.HELD_OUT


def test_a_sheet_that_no_longer_fits_the_verdicts_or_the_run_is_refused(
    marked, monkeypatch, capsys, tmp_path
):
    module, verdicts, run, causes, command = marked
    stops(module, monkeypatch, [*command[:-1], str(tmp_path / "causes.txt")], "not a .csv file")
    ran(module, monkeypatch, capsys, command)
    kept = causes.read_bytes()
    edited = ("number", "as_asked", "right_action", "right_answer", "reply_action", "reply")
    for cell in (*edited, "verdict_note", "facts_shown", "out_of_date_shown"):
        fill(causes, {"v-3": {cell: "9"}})
        stops(module, monkeypatch, command, r"\(v-3\): the cells are not the ones")
        causes.write_bytes(kept)
    # The verdict sheet: another reply marked wrong, a verdict gone or unreadable, a
    # cell changed, a row lost, the record lost.
    marks = verdicts.read_bytes()
    fill(verdicts, {"v-1": {"verdict": "wrong"}})
    stops(module, monkeypatch, command, "has 11 rows and the verdicts mark 12 replies wrong")
    for verdict in ("", "maybe"):
        fill(verdicts, {"v-1": {"verdict": verdict}})
        stops(module, monkeypatch, command, "verdicts are not all filled in and readable")
    verdicts.write_bytes(marks)
    fill(verdicts, {"v-1": {"right_answer": "another answer"}})
    stops(module, monkeypatch, command, r"Row 1 \(v-1\): the verdict sheet's cells are not")
    verdicts.write_bytes(marks)
    lines = marks.decode().splitlines(keepends=True)
    verdicts.write_text("".join(lines[:-1]))
    stops(module, monkeypatch, command, "no longer has the 13 rows it was written with")
    verdicts.write_text("".join([*lines[:-1], lines[-2]]))
    stops(module, monkeypatch, command, "no longer has the 13 rows it was written with")
    verdicts.write_bytes(marks)
    # The run: a reply changed, an action changed, another folder.
    answers = (run / "results.jsonl").read_bytes()
    rewrite(run, lambda r: r.update(reply="another reply") if r["id"] == "v-2" else None)
    stops(module, monkeypatch, command, r"Row 2 \(v-2\): the run no longer holds the reply")
    (run / "results.jsonl").write_bytes(answers)
    rewrite(run, lambda r: r.update(action="answer") if r["id"] == "v-2" else None)
    stops(module, monkeypatch, command, r"Row 2 \(v-2\): the run no longer holds the reply")
    (run / "results.jsonl").write_bytes(answers)
    stops(module, monkeypatch, [*command[:3], "elsewhere", *command[4:]], "Give --run the folder")
    record_file = verdicts.with_suffix(".json")
    record = record_file.read_bytes()
    record_file.unlink()
    stops(module, monkeypatch, command, "what the sheet was made from is not known")
    record_file.write_bytes(record)
    assert "0 of 11 rows have a cause." in ran(module, monkeypatch, capsys, command)


def test_the_knowledge_base_has_to_be_the_one_the_run_searched(marked, monkeypatch, capsys):
    module, verdicts, run, causes, command = marked
    manifest = Path(command[5]) / "manifest.jsonl"
    listed = manifest.read_bytes()
    # A document the run showed that the manifest does not list is not taken as current.
    rewrite(run, lambda r: r.update(retrieved=["docs/unknown.md"]) if r["id"] == "v-2" else None)
    stops(module, monkeypatch, command, "does not list docs/unknown.md, which the run showed")
    rewrite(run, lambda r: r.update(retrieved=[NEW]) if r["id"] == "v-2" else None)
    manifest.write_text(listed.decode() + json.dumps({"path": "docs/more.md", "status": "stale"}))
    stops(module, monkeypatch, command, "is not the knowledge base the run searched")
    manifest.unlink()
    stops(module, monkeypatch, command, "manifest.jsonl is not there")
    manifest.write_bytes(listed)
    record_file = verdicts.with_suffix(".json")
    record = json.loads(record_file.read_text())
    record_file.write_text(json.dumps(record | {"run_made_from": {"inputs": {}}}))
    stops(module, monkeypatch, command, "does not say which knowledge base the run searched")
    assert not causes.exists()


def test_a_group_with_no_row_has_no_share(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = script("failure_causes")
    rows = [{"id": "a", "verdict": "wrong"}, {"id": "b", "verdict": " Right"}]
    results = {"a": {"all_needs_retrieved": True}, "b": {"all_needs_retrieved": True}}
    table = module.wrong_by_facts_shown(rows, results)
    assert (table["yes"]["count"], table["yes"]["of"]) == (1, 2)
    assert table["no"] == {"count": 0, "of": 0} == table["none needed"]


def test_no_sheet_is_written_when_no_reply_is_marked_wrong(marked, monkeypatch):
    module, verdicts, _, causes, command = marked
    fill(verdicts, {i: {"verdict": "right"} for i in ROWS})
    stops(module, monkeypatch, command, "No reply is marked wrong")
    assert not causes.exists()
