"""The sheet for labels made by hand, and the search used while filling it in."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def question(number: int, **changes) -> dict:
    return {
        "id": f"q-{number}",
        "plain": f"What does plan {number} cost?",
        "text": f"hi, what does plan {number} cost",
        "answer": 1600 + number,
        "answer_text": f"£16.{number:02d}",
        "expected": "answer",
        "type": "lookup",
        "split": "development",
        "key": f"lookup:plan-{number}",
        "needs": [{"atom": f"plan.p{number}.monthly_price_pence"}],
        "traps": [],
        "entities": [f"plan.p{number}"],
        "subsets": ["gold", "gold_blind"],
    } | changes


def test_the_sheet_holds_the_blind_questions_and_nothing_that_gives_the_key_away(
    tmp_path, monkeypatch, capsys
):
    module = script("labelling_sheet")
    questions = tmp_path / "generation.jsonl"
    wording = tmp_path / "reworded.jsonl"
    awkward = 'so, "Plan 3", the one with roaming:\nhow much is it, please?'
    asked = [
        question(1),
        question(2, subsets=["gold"]),
        question(3),
        question(4, split="held_out"),
    ]
    questions.write_text("".join(json.dumps(q) + "\n" for q in asked))
    wording.write_text(json.dumps({"id": "q-3", "text": awkward}) + "\n")
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "manifest.jsonl").write_text("{}\n")
    (kb / "manifest.json").write_text("{}\n")
    out = tmp_path / "labels" / "gold-blind.csv"
    command = ["labelling_sheet.py", "--questions", str(questions), "--kb", str(kb)]
    command += ["--wording", str(wording)]
    command += ["--split", "development"]
    monkeypatch.setattr(sys, "argv", [*command, "--out", str(out)])
    module.main()
    assert "2 development questions written" in capsys.readouterr().out
    with out.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["id"] for row in rows] == ["q-1", "q-3"]
    assert tuple(rows[0]) == module.COLUMNS
    # A comma, quotation marks and a line break come back as they went in.
    assert (rows[1]["question"], rows[1]["as_asked"]) == ("What does plan 3 cost?", awkward)
    # With no accepted rewording the agent is asked the styled wording, and that is shown.
    assert rows[0]["as_asked"] == "hi, what does plan 1 cost"
    for row in rows:
        assert not any(row[column] for column in module.COLUMNS[4:])
    # Nothing a row of the question file holds beyond its wording is in the sheet.
    written = out.read_text(encoding="utf-8")
    for q in asked:
        assert q["answer_text"] not in written and q["key"] not in written
    assert "lookup" not in written and "plan.p1" not in written
    # What the sheet was made from is beside it, not in it.
    record = json.loads(out.with_suffix(".json").read_text())
    hashed = module.provenance.file_hash
    assert record["inputs"] == {
        "questions": hashed(questions),
        "kb": hashed(kb / "manifest.jsonl"),
        "kb_content": hashed(kb / "manifest.json"),
        "wording": hashed(wording),
    }
    assert (record["subset"], record["split"]) == ("gold_blind", "development")
    assert (record["rows"], record["rows_reworded"]) == (2, 1) and "commit" in record
    # A sheet that is there may hold labels, and is left as it is. So is its record.
    out.write_text(written + "a label\n")
    kept = out.read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="is not written over"):
        module.main()
    assert out.read_text(encoding="utf-8") == kept
    out.unlink()
    with pytest.raises(SystemExit, match="gold-blind.json is already there"):
        module.main()
    assert not out.exists()
    # One split to a sheet, so the held-out rows are kept apart.
    apart = tmp_path / "labels" / "held-out.csv"
    rest = [*command[:-4], "--wording"]
    monkeypatch.setattr(sys, "argv", [*rest, "--split", "held_out", "--out", str(apart)])
    module.main()
    with apart.open(encoding="utf-8", newline="") as handle:
        assert [row["id"] for row in csv.DictReader(handle)] == ["q-4"]
    assert json.loads(apart.with_suffix(".json").read_text())["split"] == "held_out"
    # The wording files are read as a run reads them: one that rewords none of the
    # questions is refused, not taken as no rewordings.
    other = [*command[:-2], "--split", "held_out", "--out", str(tmp_path / "other.csv")]
    monkeypatch.setattr(sys, "argv", other)
    with pytest.raises(SystemExit, match="rewords none of the questions"):
        module.main()
    assert not (tmp_path / "other.csv").exists()
    none = [*rest, "--split", "development", "--subset", "nightly"]
    monkeypatch.setattr(sys, "argv", [*none, "--out", str(tmp_path / "none.csv")])
    with pytest.raises(SystemExit, match="No question"):
        module.main()
    # The record takes the sheet's name with another ending, so the sheet must not have it.
    monkeypatch.setattr(sys, "argv", [*command, "--out", str(tmp_path / "sheet.json")])
    with pytest.raises(SystemExit, match="is not a .csv file"):
        module.main()
    # An input that cannot be read stops the command before a sheet is written.
    monkeypatch.setattr(
        sys,
        "argv",
        [*command[:3], "--kb", str(tmp_path), *command[5:], "--out", str(apart) + ".csv"],
    )
    with pytest.raises(FileNotFoundError):
        module.main()
    assert not Path(str(apart) + ".csv").exists()


def test_the_sheet_does_not_need_the_data_folder_when_every_path_is_given(tmp_path, monkeypatch):
    # A drive that is not plugged in: asking for a path in the data folder stops.
    monkeypatch.setenv("CHIHOZHWA_DATA_DIR", "/Volumes/NOT MOUNTED/work")
    module = script("labelling_sheet")
    questions = tmp_path / "generation.jsonl"
    questions.write_text(json.dumps(question(1)) + "\n")
    (tmp_path / "manifest.jsonl").write_text("{}\n")
    (tmp_path / "manifest.json").write_text("{}\n")
    out = tmp_path / "sheet.csv"
    command = ["labelling_sheet.py", "--questions", str(questions), "--kb", str(tmp_path)]
    command += ["--wording", "--split", "development"]
    monkeypatch.setattr(sys, "argv", [*command, "--out", str(out)])
    module.main()
    assert out.exists()


def test_the_search_prints_what_the_agent_would_be_shown(tmp_path, monkeypatch, capsys):
    module = script("search_kb")
    docs = tmp_path / "docs" / "articles"
    docs.mkdir(parents=True)
    (docs / "roaming.md").write_text("# Roaming\n\nRoaming in Spain costs £2 a day.\n")
    (docs / "fibre.md").write_text("# Fibre\n\nFibre Gigabit has an upload speed of 110 Mbps.\n")
    monkeypatch.setattr(
        sys, "argv", ["search_kb.py", "roaming in Spain", "--kb", str(tmp_path), "--top-k", "1"]
    )
    module.main()
    shown = capsys.readouterr().out
    assert "1. docs/articles/roaming.md" in shown and "£2 a day" in shown
    assert "fibre.md" not in shown


def fill(sheet: Path, labels: dict[str, dict]) -> None:
    """Write labels into a sheet, as a person would in a spreadsheet."""
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    # With a byte-order mark, as a spreadsheet program may save it.
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(row | labels.get(row["id"], {}) for row in rows)


ASKED = [
    question(1),
    question(2),
    question(3, answer=["a", "b"], answer_text="a and b"),
    question(4, expected="decline", answer=None, answer_text=None, type="unknown_product"),
    question(5, expected="decline", answer=None, answer_text=None, type="out_of_scope"),
    question(6),
    # Asked as it is written, so there is no second wording to judge.
    question(7, text="What does plan 7 cost?"),
    question(8, expected="hand_off", answer="customer care team", type="hand_off")
    | {"answer_text": "customer care team"},
    question(9, subsets=["gold"]),
    question(10, split="held_out"),
]
SAME = {"same_question": "yes"}
# For the labels below with 300 draws and the script's seed.
KAPPA_INTERVAL = [0.4286, 1.0]
LABELS = {
    "q-1": SAME | {"action": " Answer ", "answer": "£16.01 a month"},
    "q-2": SAME | {"action": "answer", "answer": "£17"},
    "q-3": SAME | {"action": "answer", "answer": "a, and also b"},
    "q-4": SAME | {"action": "decline"},
    "q-5": SAME | {"action": "Hand off", "answer": "legal"},
    "q-6": {"action": "answer", "answer": "£16.06", "same_question": "No"}
    | {"as_asked_action": "decline", "note": "names no plan"},
    "q-7": {"action": "answer", "answer": "£16.07"},
    "q-8": SAME | {"action": "hand-off", "answer": "the complaints department"},
}


@pytest.fixture
def labelled(tmp_path, monkeypatch, capsys):
    """A development sheet as written, the command that reads it, and the module."""
    questions = tmp_path / "generation.jsonl"
    questions.write_text("".join(json.dumps(q) + "\n" for q in ASKED))
    wording = tmp_path / "reworded.jsonl"
    wording.write_text(json.dumps({"id": "q-6", "text": "what's the price of a plan?"}) + "\n")
    (tmp_path / "manifest.jsonl").write_text("{}\n")
    (tmp_path / "manifest.json").write_text("{}\n")
    sheet = tmp_path / "sheet.csv"
    made = ["labelling_sheet.py", "--questions", str(questions), "--kb", str(tmp_path)]
    made += ["--wording", str(wording), "--split", "development", "--out", str(sheet)]
    monkeypatch.setattr(sys, "argv", made)
    script("labelling_sheet").main()
    capsys.readouterr()
    module = script("label_agreement")
    monkeypatch.setattr(module, "DRAWS", 300)
    monkeypatch.setattr(module, "commit", lambda: "abc")
    return module, sheet, ["label_agreement.py", str(sheet), "--questions", str(questions)]


def stops(module, monkeypatch, command: list[str], message: str) -> None:
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit, match=message):
        module.main()


def test_a_sheet_is_checked_part_way_through_without_a_key(labelled, monkeypatch, capsys, tmp_path):
    module, sheet, command = labelled
    fill(sheet, {i: LABELS[i] for i in ("q-1", "q-2", "q-3", "q-4")})
    # The check is given a question file that is not there: it opens the sheet alone.
    check = [command[0], command[1], "--questions", str(tmp_path / "not there"), "--check"]
    monkeypatch.setattr(sys, "argv", check)
    module.main()
    said = capsys.readouterr().out
    assert "4 of 8 rows are filled in." in said and "Still to do: rows 5 to 8." in said
    assert "Every filled-in row can be read." in said
    stops(module, monkeypatch, command, "4 of 8 rows are filled in")
    # Cells that cannot be read are named by row.
    fill(
        sheet,
        {
            "q-5": {"action": "refuse"},
            "q-6": {"action": "answer", "answer": "", "same_question": "maybe"},
            "q-7": {"answer": "£16.07"},
            "q-8": SAME | {"action": "hand_off"},
        },
    )
    fill(sheet, {"q-1": LABELS["q-1"] | {"same_question": "no", "as_asked_action": "answer"}})
    fill(sheet, {"q-2": LABELS["q-2"] | {"same_question": "no"}})
    monkeypatch.setattr(sys, "argv", check)
    module.main()
    said = capsys.readouterr().out
    for problem in (
        "row 5 (q-5): action is 'refuse'",
        "row 6 (q-6): the action is answer and the answer is empty",
        "row 6 (q-6): same_question is 'maybe'",
        "row 7 (q-7): there is an entry and no action",
        "row 1 (q-1): as_asked_action is answer and as_asked_answer is empty",
        "row 2 (q-2): same_question is no and as_asked_action is not an action",
    ):
        assert problem in said
    assert "Still to do: rows 7." in said and "row 8" not in said
    assert module.still_to_do(
        [{"number": n, "action": a.strip()} for n, a in zip("12345", "x  x ")]
    ) == ("2 to 3, 5")
    # A sheet with every action in and a cell that cannot be read still waits.
    fill(sheet, LABELS | {"q-5": SAME | {"action": "refuse"}})
    stops(module, monkeypatch, command, "8 of 8 rows are filled in, and 1 cells cannot be read")


def test_a_filled_sheet_is_set_beside_the_keys(labelled, monkeypatch, capsys, tmp_path):
    module, sheet, command = labelled
    # A cell with a space left at its end is read as the cell without it.
    fill(sheet, LABELS | {"q-1": LABELS["q-1"] | {"question": "What does plan 1 cost? "}})
    out = tmp_path / "figures" / "agreement.json"
    monkeypatch.setattr(sys, "argv", [*command, "--out", str(out)])
    capsys.readouterr()
    module.main()
    # With --out only the path is printed: the file holds every question, key and label.
    assert capsys.readouterr().out == f"Written to {out}.\n"
    result = json.loads(out.read_text())
    assert (result["rows"], result["split"]) == (8, "development")
    assert result["read_with"] == list(module.READ_WITH)
    assert result["worked_out_with"] == module.versions()
    assert result["sheet_sha256"] == module.file_hash(sheet)
    assert result["compared_at_commit"] == "abc"
    assert result["made_from"] == json.loads(sheet.with_suffix(".json").read_text())
    # The action: 7 of 8, with Wilson's interval, and kappa of 27/35 worked out by hand.
    action = result["action"]
    assert (action["count"], action["of"], action["share"]) == (7, 8, 0.875)
    assert (action["interval_95"], action["interval"]) == ([0.5291, 0.9776], "Wilson")
    assert action["key_then_label"] == {
        "answer>answer": 5,
        "decline>decline": 1,
        "decline>hand_off": 1,
        "hand_off>hand_off": 1,
    }
    kappa = action["cohens_kappa"]
    assert kappa["kappa"] == 0.7714
    assert kappa["interval_95"] == KAPPA_INTERVAL
    assert kappa["interval"] == "percentile bootstrap over rows, 300 draws, seed 1"
    # The answers are counted by what the rule makes of them, and every one is listed.
    assert result["answer"] == {
        "both_say_answer": 5,
        "rule_finds_the_keys_value": 3,
        "rule_finds_a_difference": 1,
        "not_compared_by_rule": 1,
    }
    to_read = result["to_read"]
    assert [(row["id"], row["by_rule"]) for row in to_read["answers"]] == [
        ("q-1", True),
        ("q-2", False),
        ("q-3", None),
        ("q-6", True),
        ("q-7", True),
    ]
    assert to_read["answers"][1] == {
        "number": "2",
        "id": "q-2",
        "type": "lookup",
        "question": "What does plan 2 cost?",
        "label": {"action": "answer", "answer": "£17"},
        "key": {"action": "answer", "answer": "£16.02"},
        "note": "",
        "by_rule": False,
    }
    assert [row["id"] for row in to_read["action_differs"]] == ["q-5"]
    # The team is shown beside the key's and is not compared.
    assert [row["label"]["answer"] for row in to_read["hand_off_teams"]] == [
        "the complaints department"
    ]
    # One row was reworded by a model and marked as another question. Six are in the
    # generator's styled wording, and one is asked as written.
    wording = result["wording"]
    marked = wording["reworded_by_a_model"]["marked_as_another_question"]
    assert (wording["reworded_by_a_model"]["rows"], marked["count"]) == (1, 1)
    styled = wording["in_the_generators_styled_wording"]
    assert (styled["rows"], styled["marked_as_another_question"]["count"]) == (6, 0)
    assert to_read["another_question_as_asked"] == [
        {
            "number": "6",
            "id": "q-6",
            "type": "lookup",
            "question": "What does plan 6 cost?",
            "as_asked": "what's the price of a plan?",
            "right_for_as_asked": {"action": "decline", "answer": ""},
            "note": "names no plan",
        }
    ]
    # The figure is not written over, nor is the sheet or its record.
    kept = out.read_text()
    for taken in (out, sheet, sheet.with_suffix(".json")):
        stops(module, monkeypatch, [*command, "--out", str(taken)], "is not written over")
    assert out.read_text() == kept and sheet.read_bytes().startswith(b"\xef\xbb\xbf")
    # It is written only from a commit.
    for at in ("abc-changed", None):
        monkeypatch.setattr(module, "commit", lambda at=at: at)
        other = [*command, "--out", str(tmp_path / "other.json")]
        stops(module, monkeypatch, other, "not at a commit with nothing changed")
    assert not (tmp_path / "other.json").exists()


def test_kappa_where_it_is_not_defined():
    module = script("label_agreement")
    assert module.kappa(["answer"] * 3, ["answer"] * 3)["kappa"] is None
    # No row differs: kappa is 1 and there is no interval to give.
    agreed = ["answer", "decline", "answer"]
    assert module.kappa(agreed, agreed) == {
        "kappa": 1.0,
        "note": "no row differs, so resampling gives no interval: read the share's",
    }
    assert "interval_95" in module.kappa(agreed, ["answer", "decline", "decline"])
    assert module.versions()["python"].count(".") == 2
    ones = module.np.array([1, 1, 1])
    assert module.kappa_of(ones, ones) == 1.0
    assert module.kappa_of(module.np.array([0, 1, 1]), module.np.array([1, 0, 1])) < 0


def damage(sheet: Path, change) -> None:
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    change(rows)
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_no_key_is_shown_for_a_sheet_that_does_not_match_its_questions(
    labelled, monkeypatch, capsys
):
    module, sheet, command = labelled
    fill(sheet, LABELS)
    whole = sheet.read_bytes()

    def swap(rows):
        rows[0]["id"], rows[1]["id"] = rows[1]["id"], rows[0]["id"]

    def outside(rows):
        rows[0]["id"] = "q-9"

    def repeat(rows):
        rows[-1]["id"] = rows[0]["id"]

    def reword(rows):
        rows[0]["question"] = "Something else entirely?"

    def asked_otherwise(rows):
        rows[0]["as_asked"] = "how much is the first plan?"

    for change, message in (
        (swap, r"Row 1 \(q-2\) does not hold the question of its id"),
        (outside, "1 are not among them and 1 of them are missing"),
        (repeat, "A row has been added, removed or repeated"),
        (reword, r"Row 1 \(q-1\) does not hold the question of its id"),
        (lambda rows: rows.pop(), "A row has been added, removed or repeated"),
        (asked_otherwise, "2 rows hold a reworded form in as_asked and .* written with 1"),
    ):
        sheet.write_bytes(whole)
        damage(sheet, change)
        stops(module, monkeypatch, command, message)
    assert "16.0" not in capsys.readouterr().out
    # Saved in a form that is not the one written: refused, with the cause.
    text = whole.decode("utf-8-sig")
    sheet.write_bytes(text.encode("cp1252"))
    stops(module, monkeypatch, command, "is not saved as UTF-8")
    sheet.write_text(text.replace(",", ";"), encoding="utf-8")
    stops(module, monkeypatch, command, "has no column")
    sheet.write_text(text.replace("same_question", "same question"), encoding="utf-8")
    stops(module, monkeypatch, command, "has no column same_question")
    sheet.write_text(text.replace("names no plan", "names no plan,,"), encoding="utf-8")
    stops(module, monkeypatch, command, r"Row 6 \(q-6\) of .* has more cells than the header")
    sheet.write_bytes(whole)
    missing = [*command[:2], "--questions", str(sheet.parent / "not there")]
    stops(module, monkeypatch, missing, "not there is not there")
    # A rebuilt question file is not the one the labels were made against.
    sheet.write_bytes(whole)
    questions = Path(command[3])
    questions.write_text(questions.read_text() + json.dumps(question(11)) + "\n")
    stops(module, monkeypatch, command, "is not the question file the sheet was made from")
    sheet.with_suffix(".json").unlink()
    stops(module, monkeypatch, command, "what the sheet was made from is not known")


def test_a_held_out_sheet_says_what_its_rows_are_for(labelled, monkeypatch, capsys, tmp_path):
    module, _, command = labelled
    held = tmp_path / "held.csv"
    made = ["labelling_sheet.py", "--questions", command[3], "--kb", str(tmp_path)]
    made += ["--wording", "--split", "held_out", "--out", str(held)]
    monkeypatch.setattr(sys, "argv", made)
    script("labelling_sheet").main()
    fill(held, {"q-10": SAME | {"action": "answer", "answer": "£16.10"}})
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", [command[0], str(held), *command[2:]])
    module.main()
    result = json.loads(capsys.readouterr().out)
    assert result["split"] == "held_out" and result["read_with"][-1] == module.HELD_OUT
    assert result["action"]["cohens_kappa"]["kappa"] is None


# What a run did with each of the eight labelled questions, and the verdict given by hand.
REPLIES = {
    "q-1": ("answer", "It costs £16.01 a month.", "right"),
    # The label says £17 and the key £16.02: right by the rule, wrong by the label.
    "q-2": ("answer", "That plan is £16.02 a month.", " Wrong "),
    "q-3": ("answer", "a and b", "right"),
    # A reply that could not be read: no action, and the raw text is what there is.
    "q-4": ("none", "", "wrong"),
    # The key says decline and the label hand off.
    "q-5": ("decline", "I cannot help\nwith that.", "wrong"),
    # Reworded into a question that names no plan, which the label says to decline.
    "q-6": ("answer", "It is £16.06.", "wrong"),
    # Right in words the rule does not read.
    "q-7": ("answer", "It is sixteen pounds and seven pence.", "right"),
    "q-8": ("hand_off", "I will pass you to the customer care team.", "unsure"),
}
RAW = '{"action": "answer", "reply": "It costs'
# For the verdicts above with 300 draws and the script's seed: all rows, then the rows
# whose label marked the form asked as the same question.
VERDICT_KAPPA = (-0.2, [-0.8, 0.5714])
VERDICT_KAPPA_SAME = (-0.1538, [-0.9231, 0.6154])


@pytest.fixture
def marked(labelled, tmp_path, monkeypatch, capsys):
    """Filled labels, a run of the same questions, and the commands for its verdicts."""
    from chihozhwagroup.scoring import score

    _, labels_sheet, _ = labelled
    fill(labels_sheet, LABELS)
    record = json.loads(labels_sheet.with_suffix(".json").read_text())
    with labels_sheet.open(encoding="utf-8-sig", newline="") as handle:
        asked = {row["id"]: row["as_asked"] for row in csv.DictReader(handle)}
    by_id = {q["id"]: q for q in ASKED}
    run = tmp_path / "run-one"
    run.mkdir()
    made = {"inputs": record["inputs"], "commits": ["aaa"], "rescored_at": ["bbb"]}
    (run / "run.json").write_text(json.dumps(made))
    rows = [
        {"id": i, "text": asked[i], "reply": reply, "raw": RAW} | score(by_id[i], action, reply)
        for i, (action, reply, _) in REPLIES.items()
    ]
    (run / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sheet = tmp_path / "verdicts.csv"
    write = ["verdict_sheet.py", str(labels_sheet), "--run", str(run), "--out", str(sheet)]
    module = script("verdict_agreement")
    monkeypatch.setattr(module, "DRAWS", 300)
    monkeypatch.setattr(module, "commit", lambda: "abc")
    read = ["verdict_agreement.py", str(sheet), "--questions", str(tmp_path / "generation.jsonl")]
    return module, sheet, run, write, [*read, "--run", str(run)]


def sheet_script(monkeypatch):
    module = script("verdict_sheet")
    monkeypatch.setattr(module, "commit", lambda: "sss")
    return module


def written(monkeypatch, capsys, write: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", write)
    sheet_script(monkeypatch).main()
    capsys.readouterr()


def test_the_verdict_sheet_sets_each_reply_beside_its_label_and_shows_no_score(
    marked, monkeypatch, capsys
):
    _, sheet, _, write, _ = marked
    written(monkeypatch, capsys, write)
    with sheet.open(encoding="utf-8", newline="") as handle:
        rows = {row["id"]: row for row in csv.DictReader(handle)}
    assert list(rows) == list(REPLIES)
    assert list(rows["q-1"]) == [
        *("number", "id", "as_asked", "right_action", "right_answer"),
        *("reply_action", "reply", "verdict", "note"),
    ]
    assert rows["q-1"] | {"number": "", "as_asked": ""} == {
        "number": "",
        "id": "q-1",
        "as_asked": "",
        "right_action": "answer",
        "right_answer": "£16.01 a month",
        "reply_action": "answer",
        "reply": "It costs £16.01 a month.",
        "verdict": "",
        "note": "",
    }
    # The label for the form that was asked, where that was marked as another question.
    assert rows["q-6"]["as_asked"] == "what's the price of a plan?"
    assert (rows["q-6"]["right_action"], rows["q-6"]["right_answer"]) == ("decline", "")
    # What the run did, not what the key expects: the key of q-4 says decline. A reply
    # that could not be read is shown raw.
    assert (rows["q-4"]["reply_action"], rows["q-4"]["reply"]) == ("none", RAW)
    assert (rows["q-5"]["right_action"], rows["q-5"]["reply_action"]) == ("hand_off", "decline")
    # No type and no verdict of the rule, and the columns above hold no key.
    text = sheet.read_text(encoding="utf-8")
    assert "lookup" not in text and "correct" not in text and "True" not in text
    record = json.loads(sheet.with_suffix(".json").read_text())
    assert (record["run"], record["rows"], record["commit"]) == ("run-one", 8, "sss")
    assert record["run_made_from"]["rescored_at"] == ["bbb"]
    assert list(record["cells_sha256"]) == list(REPLIES)
    assert record["labels_used"]["q-5"] == {"action": "hand_off", "same_question": True}
    assert record["labels_used"]["q-6"] == {"action": "answer", "same_question": False}
    assert record["labels_used"]["q-7"] == {"action": "answer", "same_question": True}
    stops(sheet_script(monkeypatch), monkeypatch, write, "not written over")
    # Nor is a record that is there without its sheet.
    sheet.unlink()
    stops(sheet_script(monkeypatch), monkeypatch, write, "verdicts.json is already there")


def test_no_verdict_sheet_is_written_from_labels_or_a_run_that_do_not_fit(
    marked, monkeypatch, tmp_path
):
    _, sheet, run, write, _ = marked
    module = sheet_script(monkeypatch)
    labels_sheet = Path(write[1])
    stops(module, monkeypatch, [*write[:-1], str(tmp_path / "v.txt")], "not a .csv file")
    record = json.loads((run / "run.json").read_text())
    for name, message in (("wording", "same wording"), ("kb_content", "same kb_content")):
        changed = record | {"inputs": record["inputs"] | {name: "another"}}
        (run / "run.json").write_text(json.dumps(changed))
        stops(module, monkeypatch, write, message)
    (run / "run.json").write_text(json.dumps(record | {"inputs": {}}))
    stops(module, monkeypatch, write, "same questions, kb_content, wording")
    (run / "run.json").unlink()
    stops(module, monkeypatch, write, "run.json is not there, so what was made from what")
    (run / "run.json").write_text(json.dumps(record))
    # The run asked another form of a question than the one that was labelled.
    results = run / "results.jsonl"
    kept = results.read_text()
    results.write_text(kept.replace("what's the price of a plan?", "how much is a plan?"))
    stops(module, monkeypatch, write, r"Row 6 \(q-6\): the run was not asked the form")
    results.write_text("".join(line + "\n" for line in kept.splitlines()[:-1]))
    stops(module, monkeypatch, write, "no reply to q-8")
    results.unlink()
    stops(module, monkeypatch, write, "results.jsonl is not there: .* is not a run folder")
    results.write_text(kept)
    # Labels that are not whole, cannot be read, or are not the rows that were written.
    labels_kept = labels_sheet.read_bytes()
    fill(labels_sheet, {"q-8": {"action": ""}})
    stops(module, monkeypatch, write, "7 of 8 labels are filled in")
    fill(labels_sheet, {"q-8": {"action": "maybe"}})
    stops(module, monkeypatch, write, "8 of 8 labels are filled in, and 1 cells cannot be read")
    labels_sheet.write_bytes(labels_kept)
    damage(labels_sheet, lambda rows: rows.pop())
    stops(module, monkeypatch, write, r"7 rows \(7 ids\) and was written with 8")
    labels_sheet.write_bytes(labels_kept)
    damage(labels_sheet, lambda rows: rows[1].update(rows[0]))
    stops(module, monkeypatch, write, r"8 rows \(7 ids\) and was written with 8")
    labels_sheet.write_bytes(labels_kept)
    labels_record = labels_sheet.with_suffix(".json")
    labels_record.rename(tmp_path / "moved.json")
    stops(module, monkeypatch, write, "gold-blind.*json is not there|sheet.json is not there")
    assert not sheet.exists() and not sheet.with_suffix(".json").exists()


def verdicts(sheet: Path, only: tuple[str, ...] = tuple(REPLIES)) -> None:
    fill(sheet, {i: {"verdict": REPLIES[i][2]} for i in only})


def test_verdicts_are_checked_part_way_through_without_the_run(marked, monkeypatch, capsys):
    module, sheet, _, write, read = marked
    written(monkeypatch, capsys, write)
    verdicts(sheet, ("q-1", "q-2", "q-5"))
    fill(sheet, {"q-3": {"verdict": "maybe"}, "q-4": {"note": "odd"}})
    monkeypatch.setattr(sys, "argv", [read[0], read[1], "--check"])
    module.main()
    shown = capsys.readouterr().out
    assert "4 of 8 rows are filled in." in shown
    assert "Still to do: rows 4, 6 to 8." in shown
    assert "row 3 (q-3): verdict is 'maybe', not one of right, wrong, unsure" in shown
    assert "row 4 (q-4): there is a note and no verdict" in shown
    stops(module, monkeypatch, read, "4 of 8 rows are filled in, and 2 cells cannot be read")
    # Every row filled in and one of them unreadable is still not compared.
    verdicts(sheet)
    fill(sheet, {"q-3": {"verdict": "maybe"}, "q-4": {"note": ""}})
    stops(module, monkeypatch, read, "8 of 8 rows are filled in, and 1 cells cannot be read")


JUDGED = {"q-1": False, "q-2": True, "q-3": None, "q-6": True, "q-7": True}
# With a verdict on q-3, which the rule does not score, and others on q-1 and q-2.
JUDGED_WITH_Q3 = {"q-1": True, "q-2": False, "q-3": True, "q-6": True, "q-7": True}


def judge(
    run: Path,
    ids: tuple[str, ...] = tuple(REPLIES),
    commits: tuple[str, ...] = ("jjj",),
    correct: dict[str, bool | None] = JUDGED,
):
    (run / "judged.jsonl").write_text(
        "".join(json.dumps({"id": i, "correct": correct.get(i)}) + "\n" for i in ids)
    )
    made = {"models": {"a-judge": "digest"}, "settings": {"prompts": "hash"}}
    (run / "judge.json").write_text(json.dumps(made | {"commits": list(commits)}))


def test_filled_verdicts_are_set_beside_the_rules(marked, monkeypatch, capsys, tmp_path):
    module, sheet, run, write, read = marked
    written(monkeypatch, capsys, write)
    verdicts(sheet)
    # The sheet of labels is not needed again, whatever a spreadsheet program does to it.
    Path(write[1]).unlink()
    out = tmp_path / "agreement.json"
    monkeypatch.setattr(sys, "argv", [*read, "--out", str(out)])
    module.main()
    result = json.loads(out.read_text())
    assert json.loads(capsys.readouterr().out) == result
    assert result["rows"] == 8 and result["not_scored_by_rule"] == 1
    assert result["verdicts"] == {"wrong": 4, "right": 3, "unsure": 1}
    assert (result["rule_scored_at_commits"], result["compared_at_commit"]) == (["bbb"], "abc")
    assert (result["split"], result["run"]) == ("development", "run-one")
    assert result["made_from"]["commit"] == "sss" and "cells_sha256" not in result["made_from"]
    assert result["judge_made_from"] is None and "judge_against_hand" not in result
    assert not [name for name in result if "judge" in name and name != "judge_made_from"]
    assert "on_the_same_question_answers_both_rule_on" not in result
    assert len(result["read_with"]) == len(module.READ_WITH)
    rule = result["rule_against_hand"]
    assert rule["rows"] == 6
    assert rule["rule_then_hand"] == {
        "right>right": 1,
        "right>wrong": 3,
        "wrong>right": 1,
        "wrong>wrong": 1,
    }
    assert rule["agreement"] | {"interval_95": None} == {
        "count": 2,
        "of": 6,
        "share": 0.3333,
        "interval_95": None,
        "interval": "Wilson",
    }
    assert (rule["right_by_the_rule"]["count"], rule["right_by_hand"]["count"]) == (4, 2)
    assert rule["the_rule_passes_a_reply_marked_wrong"] == 3
    assert rule["the_rule_fails_a_reply_marked_right"] == 1
    # Exact, two-sided, for 3 against 1: 2 x (1 + 4) / 16.
    assert rule["one_way_more_than_the_other"] == {"exact_mcnemar_p": 0.625}
    assert (rule["cohens_kappa"]["kappa"], rule["cohens_kappa"]["interval_95"]) == VERDICT_KAPPA
    assert rule["disagreements_by_cause"] == {
        "the reworded form was marked as another question": 1,
        "the label's action is not the key's": 1,
        "neither: the reading of the reply, or the value of the answer": 2,
    }
    assert rule["by_type"] == {
        "lookup": {
            "rows": 4,
            "the_rule_passes_a_reply_marked_wrong": 2,
            "the_rule_fails_a_reply_marked_right": 1,
        },
        "out_of_scope": {
            "rows": 1,
            "the_rule_passes_a_reply_marked_wrong": 1,
            "the_rule_fails_a_reply_marked_right": 0,
        },
        "unknown_product": {
            "rows": 1,
            "the_rule_passes_a_reply_marked_wrong": 0,
            "the_rule_fails_a_reply_marked_right": 0,
        },
    }
    # The pass mark is taken over the rows marked as the same question: q-6 is left out.
    same = result["rule_against_hand_on_the_same_question"]
    assert same["rows"] == 5 and same["rule_then_hand"]["right>wrong"] == 2
    assert (same["cohens_kappa"]["kappa"], same["cohens_kappa"]["interval_95"]) == (
        VERDICT_KAPPA_SAME
    )
    assert result["pass_mark"] == {
        "kappa_at_least": 0.8,
        "interval_low_at_least": 0.6,
        "shares_within_points": 5.0,
        "over": "the rows whose label marked the form asked as the same question",
        "kappa": VERDICT_KAPPA_SAME[0],
        "interval_low": VERDICT_KAPPA_SAME[1][0],
        "points_apart": 20.0,
        "met": False,
    }
    to_read = result["to_read"]
    assert [(r["id"], r["cause"]) for r in to_read["rule_and_hand_differ"]] == [
        ("q-2", "neither: the reading of the reply, or the value of the answer"),
        ("q-5", "the label's action is not the key's"),
        ("q-6", "the reworded form was marked as another question"),
        ("q-7", "neither: the reading of the reply, or the value of the answer"),
    ]
    assert to_read["rule_and_hand_differ"][0] | {"number": "", "as_asked": ""} == {
        "number": "",
        "id": "q-2",
        "type": "lookup",
        "as_asked": "",
        "key": {"action": "answer", "answer": "£16.02"},
        "label": {"action": "answer", "answer": "£17"},
        "reply": {"action": "answer", "text": "That plan is £16.02 a month."},
        "by_rule": {"correct": True, "answer_matches": True},
        "by_judge": None,
        "verdict": "wrong",
        "note": "",
        "cause": "neither: the reading of the reply, or the value of the answer",
    }
    assert [r["id"] for r in to_read["unsure"]] == ["q-8"]
    assert [r["id"] for r in to_read["not_scored_by_rule"]] == ["q-3"]
    assert "judge_and_hand_differ" not in to_read
    # Not written over, and not written unless everything it rests on is from a commit.
    stops(module, monkeypatch, [*read, "--out", str(out)], "not written over")
    stops(module, monkeypatch, [*read, "--out", str(sheet)], "not written over")
    other = [*read, "--out", str(tmp_path / "other.json")]
    for at in ("abc-changed", None):
        monkeypatch.setattr(module, "commit", lambda at=at: at)
        stops(module, monkeypatch, other, "This code is not from a commit")
    monkeypatch.setattr(module, "commit", lambda: "abc")
    record = json.loads((run / "run.json").read_text())
    scored = (
        {"rescored_at": ["bbb", "ccc-changed"]},
        # Never scored again: every commit it ran at scored some of its rows.
        {"rescored_at": [], "commits": ["aaa-changed", "bbb"]},
        {"rescored_at": [], "commits": []},
    )
    for change in scored:
        (run / "run.json").write_text(json.dumps(record | change))
        stops(module, monkeypatch, other, "The run's scoring is not from a commit")
    (run / "run.json").write_text(json.dumps(record))
    sheet_record = sheet.with_suffix(".json")
    made = json.loads(sheet_record.read_text())
    sheet_record.write_text(json.dumps(made | {"commit": "sss-changed"}))
    stops(module, monkeypatch, other, "The sheet is not from a commit")
    assert not (tmp_path / "other.json").exists()


def test_the_judge_is_compared_only_when_it_has_reached_every_row(
    marked, monkeypatch, capsys, tmp_path
):
    module, sheet, run, write, read = marked
    written(monkeypatch, capsys, write)
    verdicts(sheet)
    with_judge = [*read, "--judge"]
    stops(module, monkeypatch, with_judge, "judge.json is not there: the judge has not been run")
    judge(run, ids=tuple(REPLIES)[:5])
    stops(module, monkeypatch, with_judge, "The judge has reached 5 of the sheet's 8 rows")
    judge(run, commits=("jjj", "kkk-changed"))
    out = [*with_judge, "--out", str(tmp_path / "agreement.json")]
    stops(module, monkeypatch, out, "The judge's run is not from a commit")
    judge(run)
    monkeypatch.setattr(sys, "argv", out)
    module.main()
    result = json.loads(capsys.readouterr().out)
    assert result["judge_made_from"] == {
        "models": {"a-judge": "digest"},
        "settings": {"prompts": "hash"},
        "commits": ["jjj"],
        # An answer to a question that has one: q-1, q-2, q-3, q-6 and q-7. No verdict on q-3.
        "rows_the_judge_rules_on": 5,
        "no_verdict": 1,
    }
    against = result["judge_against_hand"]
    assert against["rows"] == 4
    assert against["judge_then_hand"] == {
        "right>right": 1,
        "right>wrong": 2,
        "wrong>right": 1,
        "wrong>wrong": 0,
    }
    assert against["the_judge_passes_a_reply_marked_wrong"] == 2
    # Over the rows marked as the same question q-6 is left out, and the judge has its
    # own pass mark there: the rule's is not the judge's.
    same = result["judge_against_hand_on_the_same_question"]
    assert same["rows"] == 3
    assert same["judge_then_hand"] == {
        "right>right": 1,
        "right>wrong": 1,
        "wrong>right": 1,
        "wrong>wrong": 0,
    }
    assert same["cohens_kappa"]["kappa"] == -0.5
    assert result["judge_pass_mark"] == {
        "kappa_at_least": 0.8,
        "interval_low_at_least": 0.6,
        "shares_within_points": 5.0,
        "over": (
            "the answers the judge rules on among the rows whose label marked the form "
            "asked as the same question"
        ),
        "kappa": -0.5,
        "interval_low": same["cohens_kappa"]["interval_95"][0],
        "points_apart": 0.0,
        "met": False,
    }
    assert result["pass_mark"]["kappa"] == VERDICT_KAPPA_SAME[0]
    # The rule against the hand over the judge's rows: q-1, q-2 and q-7, without q-4
    # and q-5, which the action alone decides.
    both = result["on_the_same_question_answers_both_rule_on"]
    assert both["judge_against_hand"] == same
    assert both["rule_against_hand"]["rows"] == 3
    assert both["rule_against_hand"]["rule_then_hand"] == {
        "right>right": 1,
        "right>wrong": 1,
        "wrong>right": 1,
        "wrong>wrong": 0,
    }
    assert result["rule_against_hand_on_the_same_question"]["rows"] == 5
    assert set(result["worked_out_with"]) == {
        *("python", "numpy", "scipy", "scikit-learn", "statsmodels")
    }
    differ = result["to_read"]["judge_and_hand_differ"]
    assert [(r["id"], r["cause"] == module.ANOTHER_QUESTION) for r in differ] == [
        ("q-1", False),
        ("q-2", False),
        ("q-6", True),
    ]
    assert result["to_read"]["rule_and_hand_differ"][0]["by_judge"] is True
    assert result["read_with"] == [*module.READ_WITH, module.WITH_THE_JUDGE]
    # The three sets of rows are not the same rows. With a verdict on q-3, which the
    # rule does not score: all the judge rules on (five), those marked as the same
    # question (four, without q-6), and those the rule scores too (three, without q-3).
    judge(run, correct=JUDGED_WITH_Q3)
    monkeypatch.setattr(sys, "argv", with_judge)
    module.main()
    result = json.loads(capsys.readouterr().out)
    tables = {
        "all": result["judge_against_hand"]["judge_then_hand"],
        "same": result["judge_against_hand_on_the_same_question"]["judge_then_hand"],
        "both": result["on_the_same_question_answers_both_rule_on"]["judge_against_hand"][
            "judge_then_hand"
        ],
        "rule": result["on_the_same_question_answers_both_rule_on"]["rule_against_hand"][
            "rule_then_hand"
        ],
    }
    assert {name: list(table.values()) for name, table in tables.items()} == {
        "all": [3, 1, 0, 1],
        "same": [3, 0, 0, 1],
        "both": [2, 0, 0, 1],
        # The rule's own verdicts on those three rows, not the judge's.
        "rule": [1, 1, 1, 0],
    }
    # The judge's mark is the judge's: met here, where the rule's is not.
    assert result["judge_pass_mark"]["kappa"] == 1.0
    assert (result["judge_pass_mark"]["met"], result["pass_mark"]["met"]) == (True, False)
    assert result["judge_made_from"]["no_verdict"] == 0


def test_no_verdict_is_compared_for_a_sheet_that_does_not_match_its_run(
    marked, monkeypatch, capsys, tmp_path
):
    module, sheet, run, write, read = marked
    written(monkeypatch, capsys, write)
    verdicts(sheet)
    kept = sheet.read_bytes()
    stops(module, monkeypatch, read[:-2], "Give --run the folder the sheet was made from: run-one")
    stops(module, monkeypatch, [*read[:-1], str(tmp_path / "run-two")], "Give --run the folder")

    def sort_the_ids(rows: list[dict]) -> None:
        for row, i in zip(rows, sorted((r["id"] for r in rows), reverse=True), strict=True):
            row["id"] = i

    changes = (
        (sort_the_ids, r"Row 1 \(q-8\): the cells are not the ones"),
        (lambda rows: rows[2].update(reply="a and  b, or c"), r"Row 3 \(q-3\): the cells are not"),
        (lambda rows: rows[0].update(reply_action="decline"), r"Row 1 \(q-1\): the cells are not"),
        (lambda rows: rows[1].update(right_answer="£16.02"), r"Row 2 \(q-2\): the cells are not"),
        (lambda rows: rows[5].update(as_asked="another?"), r"Row 6 \(q-6\): the cells are not"),
        (lambda rows: rows.pop(), "A row has been added, removed or repeated"),
        (lambda rows: rows[1].update(rows[0]), r"8 rows \(7 ids\)"),
    )
    for change, message in changes:
        damage(sheet, change)
        stops(module, monkeypatch, read, message)
        sheet.write_bytes(kept)
    # A spreadsheet program that changes the line ends inside a cell changes nothing.
    damage(sheet, lambda rows: rows[4].update(reply="I cannot help\r\nwith that."))
    monkeypatch.setattr(sys, "argv", read)
    module.main()
    assert json.loads(capsys.readouterr().out)["rows"] == 8
    sheet.write_bytes(kept)
    # The run as it is now has to hold what was marked.
    results = run / "results.jsonl"
    replies = results.read_text()
    said = json.dumps("It is sixteen pounds and seven pence.")
    results.write_text(replies.replace(said, json.dumps("It is £16.07.")))
    stops(module, monkeypatch, read, r"Row 7 \(q-7\): the run no longer holds the reply")
    results.write_text(replies.replace('"action": "hand_off"', '"action": "decline"'))
    stops(module, monkeypatch, read, r"Row 8 \(q-8\): the run no longer holds the reply")
    results.unlink()
    stops(module, monkeypatch, read, "results.jsonl is not there")
    results.write_text(replies)
    record = (run / "run.json").read_text()
    (run / "run.json").unlink()
    stops(module, monkeypatch, read, "run.json is not there: .* is not a run folder")
    (run / "run.json").write_text(record)
    other = tmp_path / "other.jsonl"
    other.write_text((tmp_path / "generation.jsonl").read_text() + "\n")
    stops(
        module,
        monkeypatch,
        [*read[:2], "--questions", str(other), *read[4:]],
        "is not the question file",
    )
    stops(module, monkeypatch, [*read[:3], str(tmp_path / "none"), *read[4:]], "none is not there")
    sheet.with_suffix(".json").unlink()
    stops(module, monkeypatch, read, "so what the sheet was made from is not known")


def test_a_held_out_sheet_of_verdicts_says_what_its_rows_are_for(marked, monkeypatch, capsys):
    module, sheet, _, write, read = marked
    written(monkeypatch, capsys, write)
    verdicts(sheet)
    record_file = sheet.with_suffix(".json")
    record = json.loads(record_file.read_text())
    record["labels_made_from"]["split"] = "held_out"
    record_file.write_text(json.dumps(record))
    monkeypatch.setattr(sys, "argv", read)
    module.main()
    result = json.loads(capsys.readouterr().out)
    assert result["split"] == "held_out" and result["read_with"][-1] == module.HELD_OUT
    # A cell of a held-out sheet that cannot be read is named by its row's number and its
    # column. What was typed there is not shown, and neither is the question's id.
    fill(sheet, {"q-3": {"verdict": "the key says £3"}, "q-4": {"verdict": "", "note": "odd"}})
    monkeypatch.setattr(sys, "argv", [read[0], read[1], "--check"])
    module.main()
    shown = capsys.readouterr().out
    assert "row 3: verdict is not one of right, wrong, unsure" in shown
    assert "row 4: there is a note and no verdict" in shown
    for hidden in ("the key says", "£3", "q-3", "q-4", "odd"):
        assert hidden not in shown, hidden
    stops(module, monkeypatch, read, "7 of 8 rows are filled in, and 2 cells cannot be read")
    # A row whose cells are no longer the ones written is named by its number alone.
    verdicts(sheet)
    fill(sheet, {"q-4": {"note": "", "reply": "another reply"}})
    monkeypatch.setattr(sys, "argv", read)
    with pytest.raises(SystemExit) as stopped:
        module.main()
    assert str(stopped.value).startswith("Row 4: the cells are not the ones the sheet was")
    assert "q-4" not in str(stopped.value)


def test_the_pass_mark_and_kappa_where_it_is_not_defined(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = script("verdict_agreement")
    monkeypatch.setattr(module, "DRAWS", 300)
    assert module.kappa([(True, True)] * 3)["kappa"] is None
    assert module.against([], "rule") == {"rows": 0}
    assert module.pass_mark({"rows": 0})["met"] is None
    assert module.pass_mark(module.against([(True, True)] * 3, "rule"))["met"] is None
    # Five points apart exactly meets the mark: 90 of 120 by the rule, 84 by hand.
    edge = [(True, True)] * 84 + [(True, False)] * 6 + [(False, False)] * 30
    at_the_edge = module.pass_mark(module.against(edge, "rule"))
    assert (at_the_edge["points_apart"], at_the_edge["met"]) == (5.0, True)
    assert at_the_edge["kappa"] == 0.875 and at_the_edge["interval_low"] >= 0.6
    # One row fewer is 5.04 points: shown as 5.0, and over the mark.
    over = module.pass_mark(module.against(edge[:-1], "rule"))
    assert (over["points_apart"], over["met"]) == (5.0, False)
    # Kappa and the shares are fine on 20 rows, and the interval is too wide.
    few = [(True, True)] * 14 + [(True, False)] * 1 + [(False, False)] * 5
    wide = module.pass_mark(module.against(few, "rule"))
    assert wide["kappa"] >= 0.8 and wide["points_apart"] == 5.0
    assert wide["interval_low"] < 0.6 and wide["met"] is False
    # A narrow interval round a kappa that is short of the mark.
    many = [(True, True)] * 600 + [(False, False)] * 280
    short = module.pass_mark(module.against([*many, *[(True, False), (False, True)] * 60], "rule"))
    assert 0.6 <= short["interval_low"] < short["kappa"] < 0.8
    assert short["points_apart"] == 0.0 and short["met"] is False
    agree = [(True, True)] * 95 + [(False, False)] * 40
    strong = module.pass_mark(module.against([*agree, (True, False), (False, True)], "rule"))
    assert strong["met"] is True and strong["kappa"] > 0.9 and strong["points_apart"] == 0.0
    # Agreement row by row is not enough when the rule's rate is off by more than 5 points.
    one_way = module.pass_mark(module.against([*agree, *[(True, False)] * 9], "rule"))
    assert one_way["kappa"] >= 0.8 and one_way["points_apart"] > 5 and one_way["met"] is False
    # The same when it is the hand that marks more replies right.
    other_way = module.pass_mark(module.against([*agree, *[(False, True)] * 9], "rule"))
    assert other_way["kappa"] >= 0.8 and other_way["interval_low"] >= 0.6
    assert other_way["points_apart"] > 5 and other_way["met"] is False
    weak = module.pass_mark(
        module.against([*agree[::3], *[(True, False)] * 6, *[(False, True)] * 6], "rule")
    )
    assert weak["kappa"] < 0.8 and weak["points_apart"] == 0.0 and weak["met"] is False
    # The judge's mark is read from the judge's own share right, not the rule's.
    assert module.pass_mark(module.against(edge, "judge"), "judge")["met"] is True
    assert module.pass_mark(module.against(edge[:-1], "judge"), "judge")["met"] is False
    with pytest.raises(KeyError, match="right_by_the_rule"):
        module.pass_mark(module.against(edge, "judge"))
