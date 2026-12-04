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
