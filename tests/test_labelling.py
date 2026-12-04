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
    module.main()
    result = json.loads(out.read_text())
    assert (result["rows"], result["split"]) == (8, "development")
    assert result["read_with"] == list(module.READ_WITH)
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
