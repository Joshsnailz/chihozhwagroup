"""The sheet the gold questions' answer keys are checked in by hand, and its count."""

import csv
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from chihozhwagroup.facts import Procedure, load_all
from chihozhwagroup.mockdata import facts_hash
from chihozhwagroup.provenance import file_hash

SCRIPTS = Path(__file__).parent.parent / "scripts"
FACTS = Path(__file__).parent.parent / "facts"
AWKWARD = 'so, "Plan 3", the one with roaming:\nhow much is it, please?'


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def question(number: int, **changes) -> dict:
    return {
        "id": f"g-{number}",
        "plain": f"What does plan {number} cost?",
        "text": f"hi, what does plan {number} cost",
        "answer": 1600 + number,
        "answer_text": f"£16.{number:02d}",
        "expected": "answer",
        "type": "lookup",
        "split": "development",
        "key": f"lookup:plan-{number}",
        "needs": [
            {
                "atom": f"plan.p{number}.monthly_price_pence",
                "value": 1600 + number,
                "item": None,
                "announced": False,
            }
        ],
        "traps": [],
        "entities": [f"plan.p{number}"],
        "subsets": ["gold"],
    } | changes


ZONE = [
    {
        "atom": "roaming-zone.zone-c.countries",
        "value": ["Brazil", "India"],
        "item": "India",
        "announced": False,
    },
    {"atom": "plan.p2.included_roaming_zones", "value": [], "item": "zone-c", "announced": False},
    {"atom": "plan.p2.roaming_capped", "value": True, "item": None, "announced": True},
]
QUESTIONS = [
    question(1),
    question(2, type="compute", needs=ZONE),
    # Reworded, with a comma, quotation marks and a line break in the form asked.
    question(3),
    # Blind-labelled: its key is not to be shown here.
    question(4, subsets=["gold", "gold_blind"]),
    # Not gold.
    question(5, subsets=["nightly"]),
    question(6, split="held_out"),
    question(
        7, expected="decline", type="unknown_product", needs=[], answer=None, answer_text="No Peru."
    ),
    # The answer key of g-1 in two more questions, one of them held-out and not gold.
    question(8, key="lookup:plan-1"),
    question(9, key="lookup:plan-1", split="held_out", subsets=["nightly"]),
    question(10, expected="hand_off", type="hand_off", answer_text="the support team"),
    # Blind-labelled and held-out: its label is the last to be made.
    question(11, split="held_out", subsets=["gold", "gold_blind"]),
    # Development questions that would show what g-11's label is to find: one rests on
    # its fact, the other has its answer key.
    question(12, needs=[*ZONE[:1], question(11)["needs"][0]]),
    question(13, key="lookup:plan-11"),
]
# What no output for the held-out sheet may hold of its one row, g-6: the key's value,
# the key's id past the colon, the question, the answer and the question's id.
HIDDEN = ("£16.06", "plan-6", "plan 6", "1606", "g-6")
# The verdict, asks_something_else and note for each row of the development sheet.
MARKS = {
    "g-1": ("wrong", "", "adds the setup fee"),
    "g-2": ("Right", "", ""),
    "g-3": ("right", "Yes", "asks about roaming"),
    "g-7": ("unsure", "", "Peru may be priced as unlisted"),
    # Typed with a capital, and marked as asking something else though it is not reworded.
    "g-8": ("Wrong", "yes", ""),
    "g-10": ("right", "no", ""),
}


@pytest.fixture
def made(tmp_path, monkeypatch):
    """A question file with its wording and knowledge base, and the command for a sheet."""
    questions = tmp_path / "generation.jsonl"
    questions.write_text("".join(json.dumps(q) + "\n" for q in QUESTIONS))
    (tmp_path / "manifest.json").write_text(json.dumps({"facts_sha256": facts_hash(FACTS)}))
    wording = tmp_path / "reworded.jsonl"
    wording.write_text(json.dumps({"id": "g-3", "text": AWKWARD}) + "\n")
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "manifest.jsonl").write_text("{}\n")
    (kb / "manifest.json").write_text("{}\n")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sheet = tmp_path / "labels" / "gold-keys.csv"
    write = ["gold_key_sheet.py", "--questions", str(questions), "--kb", str(kb)]
    write += ["--facts", str(FACTS)]
    write += ["--blind-sheet", str(blind_sheet(questions, "development", ["g-4"]))]
    write += ["--wording", str(wording), "--split", "development", "--out", str(sheet)]
    return questions, sheet, write


def blind_sheet(questions: Path, split: str, ids: list[str], to_do: int = 0, **record) -> Path:
    """A sheet of blind labels for one split with its record, filled in but for `to_do` rows."""
    columns = script("labelling_sheet").COLUMNS
    path = questions.with_name(f"blind-{split}.csv")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for n, name in enumerate(ids, 1):
            label = {"number": n, "id": name, "action": "" if n <= to_do else "answer"}
            writer.writerow(dict.fromkeys(columns, "") | label)
    made = {"subset": "gold_blind", "split": split, "inputs": {"questions": file_hash(questions)}}
    path.with_suffix(".json").write_text(json.dumps(made | record))
    return path


def with_both(write: list[str], questions: Path, **changes) -> list[str]:
    """The command with the held-out blind labels given too."""
    at = write.index("--blind-sheet") + 2
    return [*write[:at], str(blind_sheet(questions, "held_out", ["g-11"], **changes)), *write[at:]]


def write_sheet(monkeypatch, capsys, write: list[str], at: str | None = "sss") -> str:
    module = script("gold_key_sheet")
    monkeypatch.setattr(module.provenance, "commit", lambda: at)
    monkeypatch.setattr(sys, "argv", write)
    module.main()
    return capsys.readouterr().out


def counting(monkeypatch, at: str | None = "abc"):
    module = script("gold_key_counts")
    monkeypatch.setattr(module, "commit", lambda: at)
    return module


def read(sheet: Path) -> list[dict]:
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fill(sheet: Path, marks: dict[str, tuple[str, str, str]], **changes) -> None:
    """Fill the sheet in as a program on another machine would: CRLF line ends, a BOM."""
    rows = read(sheet)
    for row in rows:
        if row["id"] in marks:
            row["verdict"], row["asks_something_else"], row["note"] = marks[row["id"]]
        row |= changes.get(row["id"].replace("-", "_"), {})
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(rows)


def stops(module, monkeypatch, command: list[str], message: str) -> None:
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit, match=message):
        module.main()


def test_the_sheet_sets_each_gold_key_beside_its_question_and_its_facts(made, monkeypatch, capsys):
    _, sheet, write = made
    out = write_sheet(monkeypatch, capsys, write)
    assert "6 development questions written" in out and "1 of them in a reworded form" in out
    assert "2 more are kept back until the other split's blind labels are finished" in out
    rows = read(sheet)
    # Gold and development, in the order of the question file, without the blind-labelled
    # one, and without the two that share a fact or a key with a blind question still to label.
    assert [row["id"] for row in rows] == ["g-1", "g-2", "g-3", "g-7", "g-8", "g-10"]
    assert [row["number"] for row in rows] == ["1", "2", "3", "4", "5", "6"]
    assert tuple(rows[0]) == script("gold_key_sheet").COLUMNS
    first = {name: rows[0][name] for name in ("question", "as_asked", "expected", "key")}
    assert first == {
        "question": "What does plan 1 cost?",
        "as_asked": "hi, what does plan 1 cost",
        "expected": "answer",
        "key": "£16.01",
    }
    assert rows[0]["rests_on"] == "plan.p1.monthly_price_pence = 1601"
    # A list, the item asked about, an empty list and a yes or no.
    assert rows[1]["rests_on"].split("\n") == [
        "roaming-zone.zone-c.countries = Brazil, India [asked about: India]",
        "plan.p2.included_roaming_zones = (none) [asked about: zone-c]",
        "plan.p2.roaming_capped = yes",
    ]
    # The form asked comes back as it went in.
    assert (rows[2]["question"], rows[2]["as_asked"]) == ("What does plan 3 cost?", AWKWARD)
    # A question to decline rests on no fact, and a hand-off's key is the team.
    assert (rows[3]["expected"], rows[3]["key"], rows[3]["rests_on"]) == ("decline", "No Peru.", "")
    assert (rows[5]["expected"], rows[5]["key"]) == ("hand_off", "the support team")
    for row in rows:
        assert not any(row[name] for name in ("verdict", "asks_something_else", "note"))
    record = json.loads(sheet.with_suffix(".json").read_text())
    assert (record["commit"], record["subset"], record["left_out"]) == ("sss", "gold", "gold_blind")
    assert (record["split"], record["rows"], record["rows_reworded"]) == ("development", 6, 1)
    assert sorted(record["inputs"]) == ["facts", "kb", "kb_content", "questions", "wording"]
    assert record["inputs"]["facts"] == facts_hash(FACTS)
    assert record["blind_labels_finished_for"] == ["development"]
    assert record["kept_back"]["ids"] == ["g-12", "g-13"]
    assert list(record["row"]) == [row["id"] for row in rows]
    assert [entry["reworded"] for entry in record["row"].values()] == [False, False, True] + [
        False
    ] * 3
    hashes = [entry["cells_sha256"] for entry in record["row"].values()]
    assert len(set(hashes)) == 6 and all(len(found) == 64 for found in hashes)


def test_a_fact_shows_its_earlier_values_and_a_procedure_its_steps():
    module = script("gold_key_sheet")
    assert [module.shown(v) for v in (False, True, [], ["a", False], 2450)] == [
        "no",
        "yes",
        "(none)",
        "a, no",
        "2450",
    ]
    facts = module.Held(
        now={"plan.p.price": 2600, "plan.q.open": False, "procedure.w.step_order": ["a", "b"]},
        changes={
            "plan.p.price": [("2025-04-01", 2300), ("2026-04-01", 2450)],
            "plan.q.open": [("2026-06-01", True)],
        },
        steps={"procedure.w.step_order": [("a", "customer", "Move it."), ("b", "agent", "Test.")]},
    )

    def need(atom: str, value: object, **more) -> dict:
        return {"atom": atom, "value": value, "item": None, "announced": False} | more

    history = "changed on 2025-04-01, 2300 before that; changed on 2026-04-01, 2450 before that"
    # The value today: its history is shown, and it is not marked as an earlier one.
    assert module.rests_on([need("plan.p.price", 2600)], facts) == (
        f"plan.p.price = 2600 [{history}; now 2600]"
    )
    # A value from before a change is marked, whether or not the question is about the change.
    for announced in (False, True):
        asked = need("plan.p.price", 2450, announced=announced)
        assert module.rests_on([asked], facts) == (
            f"plan.p.price = 2450 [an earlier value] [{history}; now 2600]"
        )
    assert module.rests_on([need("plan.q.open", True, item="x")], facts) == (
        "plan.q.open = yes [asked about: x] [an earlier value] "
        "[changed on 2026-06-01, yes before that; now no]"
    )
    # A procedure's order is followed by its steps, each with who does it and its text.
    steps = [need("procedure.w.step_order", ["a", "b"]), need("plan.r.price", 5)]
    assert module.rests_on(steps, facts).split("\n") == [
        "procedure.w.step_order = a, b",
        "  step 1, a, done by the customer: Move it.",
        "  step 2, b, done by the agent: Test.",
        "plan.r.price = 5",
    ]
    # A program may change the line ends inside a cell: the row is still the row.
    row = dict.fromkeys(module.COLUMNS, "x")
    assert module.cells_hash(row | {"rests_on": "a = 1\r\n  step 1"}) == module.cells_hash(
        row | {"rests_on": "a = 1\n  step 1"}
    )
    assert module.cells_hash(row | {"rests_on": "a = 1 step 2"}) != module.cells_hash(
        row | {"rests_on": "a = 1\n  step 1"}
    )
    assert module.cells_hash(row | {"verdict": "right", "note": "n"}) == module.cells_hash(row)


def test_changes_are_given_in_the_order_they_were_made_and_step_facts_count_as_shown():
    module = script("gold_key_sheet")

    def change(day: dt.date, before: int) -> SimpleNamespace:
        return SimpleNamespace(field="price", changed_on=day, previous_value=before)

    # The facts file lists the later change first.
    plan = SimpleNamespace(
        id="p", changes=[change(dt.date(2026, 4, 1), 2450), change(dt.date(2025, 4, 1), 2300)]
    )
    area = SimpleNamespace(
        atoms=lambda: [SimpleNamespace(id="plan.p.price", value=2600)],
        entities=lambda: [("plan", plan)],
    )
    facts = module.held([area])
    assert facts.changes == {"plan.p.price": [("2025-04-01", 2300), ("2026-04-01", 2450)]}
    assert facts.now == {"plan.p.price": 2600} and facts.steps == {}
    # A row on a procedure's order shows who does each step, which is a fact of its own.
    shown = module.Held(steps={"procedure.w.step_order": [("a", "customer", "Move it.")]})
    ordered = {"key": "next-step:w:a", "needs": [{"atom": "procedure.w.step_order"}]}
    assert module.facts_shown(ordered, shown) == {
        "procedure.w.step_order",
        "procedure.w.a.actioned_by",
    }
    who = {"key": "who-does:w:a", "needs": [{"atom": "procedure.w.a.actioned_by"}]}
    other = {"key": "lookup:x", "needs": [{"atom": "plan.x.price"}]}
    assert module.shares_with(ordered, [who], shown)
    assert not module.shares_with(ordered, [who], module.Held())
    assert not module.shares_with(ordered, [other], shown)
    assert module.shares_with(ordered | {"key": "lookup:x"}, [other], shown)
    assert not module.shares_with(ordered, [], shown)


def test_the_facts_files_give_each_change_and_each_step():
    module = script("gold_key_sheet")
    areas = load_all(FACTS)
    facts = module.held(areas)
    changed = [
        (kind, entity) for area in areas for kind, entity in area.entities() if entity.changes
    ]
    procedures = [e for area in areas for _, e in area.entities() if isinstance(e, Procedure)]
    assert changed and procedures
    assert sum(len(found) for found in facts.changes.values()) == sum(
        len(entity.changes) for _, entity in changed
    )
    kind, entity = changed[0]
    change = min(entity.changes, key=lambda c: c.changed_on)
    atom = f"{kind}.{entity.id}.{change.field}"
    assert facts.changes[atom][0] == (change.changed_on.isoformat(), change.previous_value)
    assert facts.now[atom] == getattr(entity, change.field) != change.previous_value
    days = [day for day, _ in facts.changes[atom]]
    assert days == sorted(days)
    line = module.rests_on([{"atom": atom, "value": change.previous_value}], facts)
    assert f"[an earlier value] [changed on {change.changed_on.isoformat()}, " in line
    procedure = procedures[0]
    steps = facts.steps[f"procedure.{procedure.id}.step_order"]
    assert steps == [(step.id, step.actioned_by, step.instruction) for step in procedure.steps]
    assert facts.now[f"procedure.{procedure.id}.step_order"] == [
        step.id for step in procedure.steps
    ]
    assert len(facts.steps) == len(procedures)


def test_the_blind_labels_come_before_the_keys_are_shown(made, monkeypatch, capsys):
    questions, sheet, write = made
    module = script("gold_key_sheet")
    monkeypatch.setattr(module.provenance, "commit", lambda: "sss")
    apart = sheet.with_name("held-out.csv")
    held_out = [*write[:-6], "--wording", "--split", "held_out", "--out", str(apart)]
    # The held-out keys wait for the held-out blind labels, every one of them.
    stops(module, monkeypatch, held_out, "blind labels of the held_out questions come before")
    stops(module, monkeypatch, with_both(held_out, questions, to_do=1), "1 of the 1 blind labels")
    assert not apart.exists()
    assert "1 held_out questions written" in write_sheet(
        monkeypatch, capsys, with_both(held_out, questions)
    )
    assert [row["id"] for row in read(apart)] == ["g-6"]
    record = json.loads(apart.with_suffix(".json").read_text())
    assert (record["split"], record["kept_back"]["ids"]) == ("held_out", [])
    assert record["blind_labels_finished_for"] == ["development", "held_out"]
    # With both sets of blind labels finished, nothing of the development sheet is kept back.
    out = write_sheet(monkeypatch, capsys, with_both(write, questions))
    assert "8 development questions written" in out and "kept back" not in out
    assert [row["id"] for row in read(sheet)][-2:] == ["g-12", "g-13"]
    for file in (sheet, sheet.with_suffix(".json")):
        file.unlink()
    # The development blind labels not finished, or not given.
    blind_sheet(questions, "development", ["g-4"], to_do=1)
    stops(module, monkeypatch, write, "1 of the 1 blind labels in blind-development.csv are still")
    alone = with_both(write, questions)
    alone.pop(alone.index("--blind-sheet") + 1)
    stops(module, monkeypatch, alone, "blind labels of the development questions come before")
    # A sheet that is not this question file's blind labels for one split.
    blind_sheet(questions, "development", ["g-4", "g-1"])
    stops(module, monkeypatch, write, "does not hold the 1 blind-labelled development questions")
    blind_sheet(questions, "development", ["g-1"])
    stops(module, monkeypatch, write, "does not hold the 1 blind-labelled development questions")
    blind_sheet(questions, "development", ["g-4", "g-4"])
    stops(module, monkeypatch, write, "does not hold the 1 blind-labelled development questions")
    blind_sheet(questions, "development", ["g-4"], inputs={})
    stops(module, monkeypatch, write, "is not a sheet of blind labels")
    blind_sheet(questions, "development", ["g-4"], subset="gold")
    stops(module, monkeypatch, write, "is not a sheet of blind labels")
    blind_sheet(questions, "development", ["g-4"], inputs={"questions": "another"})
    stops(module, monkeypatch, write, "was written from another question file")
    blind_sheet(questions, "development", ["g-4"]).with_suffix(".json").unlink()
    stops(module, monkeypatch, write, "blind-development.json is not there")
    assert not sheet.exists() and not sheet.with_suffix(".json").exists()


def test_the_rows_kept_back_are_written_to_a_sheet_of_their_own(made, monkeypatch, capsys):
    questions, sheet, write = made
    write_sheet(monkeypatch, capsys, write)
    rest = sheet.with_name("gold-keys-rest.csv")
    later = [*with_both(write, questions)[:-1], str(rest), "--already-in", str(sheet)]
    out = write_sheet(monkeypatch, capsys, later)
    assert "2 development questions written" in out and "kept back" not in out
    rows = read(rest)
    assert [(row["number"], row["id"]) for row in rows] == [("1", "g-12"), ("2", "g-13")]
    record = json.loads(rest.with_suffix(".json").read_text())
    assert record["already_in"] == {"gold-keys.csv": 6} and record["kept_back"]["ids"] == []
    assert json.loads(sheet.with_suffix(".json").read_text())["already_in"] == {}
    # The second sheet is counted by itself, and its count says what it leaves out.
    fill(rest, {"g-12": ("right", "", ""), "g-13": ("right", "", "")})
    module = counting(monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["gold_key_counts.py", str(rest), "--questions", str(questions)]
    )
    module.main()
    result = json.loads(capsys.readouterr().out)
    assert result["rows"] == 2 and len(result["read_with"]) == len(module.READ_WITH) + 1
    assert "not in an earlier sheet of the split (gold-keys.csv: 6 rows)" in result["read_with"][-1]
    # Nothing is left once every row is in an earlier sheet, and an earlier sheet has to
    # be one of this split's.
    sheets = script("gold_key_sheet")
    monkeypatch.setattr(sheets.provenance, "commit", lambda: "sss")
    again = [*later[:-3], str(sheet.with_name("third.csv")), "--already-in", str(sheet), str(rest)]
    stops(sheets, monkeypatch, again, "not in an earlier sheet, and free to be shown")
    record_file = rest.with_suffix(".json")
    record_file.write_text(json.dumps(record | {"split": "held_out"}))
    stops(
        sheets, monkeypatch, again, "gold-keys-rest.csv is not an earlier sheet of the development"
    )
    record_file.unlink()
    stops(sheets, monkeypatch, again, "gold-keys-rest.json is not there")
    assert not sheet.with_name("third.csv").exists()


def held_out_sheet(made, monkeypatch, capsys, marks: dict[str, tuple[str, str, str]]) -> Path:
    """A held-out sheet of the one held-out gold question that is not blind, filled in."""
    questions, sheet, write = made
    apart = sheet.with_name("held-out.csv")
    held_out = [*write[:-6], "--wording", "--split", "held_out", "--out", str(apart)]
    write_sheet(monkeypatch, capsys, with_both(held_out, questions))
    fill(apart, marks)
    return apart


@pytest.mark.parametrize("verdict", ["wrong", "unsure"])
def test_the_count_of_a_held_out_sheet_holds_no_key_question_or_note(
    made, monkeypatch, capsys, tmp_path, verdict
):
    questions = made[0]
    apart = held_out_sheet(made, monkeypatch, capsys, {"g-6": (verdict, "yes", "the fee, £3")})
    module = counting(monkeypatch)
    out = tmp_path / "held-out-counts.json"
    command = ["gold_key_counts.py", str(apart), "--questions", str(questions), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", command)
    module.main()
    printed = capsys.readouterr().out
    result = json.loads(out.read_text(encoding="utf-8"))
    assert json.loads(printed) == result
    assert len(result["read_with"]) == len(module.READ_WITH) + 2
    assert result["read_with"][-2:] == [module.HELD_OUT, module.BY_NUMBER_ALONE]
    # The row is listed by its number, its type and the first part of its answer key's id.
    listed = {"number": "1", "type": "lookup", "answer_key_prefix": "lookup"}
    other = "unsure" if verdict == "wrong" else "wrong"
    assert result["to_put_right"] == {verdict: [listed], other: []}
    assert result["verdicts"] == {verdict: 1}
    assert result["answer_keys_marked_wrong"] == (1 if verdict == "wrong" else 0)
    # The row is not reworded and is marked as asking something else: counted apart, and
    # named by its number in the sheet where a development sheet's count gives its id.
    assert result["rows_not_reworded_marked_as_asking_something_else"] == {
        "count": 1,
        "of": 1,
        "numbers": ["1"],
    }
    # Nothing of the key's value, its id past the colon, the question, the wording or the
    # note is in what is written or printed, and no question's id.
    for hidden in (*HIDDEN, "the fee", "£3"):
        assert hidden not in printed, hidden
    assert "no question's id is" in module.BY_NUMBER_ALONE
    # The sheet itself still holds them: it is the output that leaves them out.
    assert "£16.06" in apart.read_text(encoding="utf-8-sig")


def test_the_count_of_a_held_out_sheet_names_no_question_that_was_kept_back(
    made, monkeypatch, capsys
):
    questions = made[0]
    apart = held_out_sheet(made, monkeypatch, capsys, {"g-6": ("right", "", "")})
    # A held-out sheet written while two of its split's questions were kept back.
    record_file = apart.with_suffix(".json")
    record = json.loads(record_file.read_text())
    assert record["kept_back"]["ids"] == []
    record["kept_back"]["ids"] = ["g-77", "g-78"]
    record_file.write_text(json.dumps(record))
    module = counting(monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["gold_key_counts.py", str(apart), "--questions", str(questions)]
    )
    module.main()
    printed = capsys.readouterr().out
    result = json.loads(printed)
    # How many, and why, and not which.
    assert result["made_from"]["kept_back"] == {
        "because": record["kept_back"]["because"],
        "count": 2,
    }
    assert any(
        note.startswith("2 gold questions of this split were kept back")
        for note in (result["read_with"])
    )
    assert result["rows_not_reworded_marked_as_asking_something_else"] == {
        "count": 0,
        "of": 1,
        "numbers": [],
    }
    for hidden in (*HIDDEN, "g-77", "g-78"):
        assert hidden not in printed, hidden
    # A development sheet's count still says which were kept back.
    assert module.made_from(
        {"split": "development", "kept_back": {"ids": ["g-12"]}, "row": {}}
    ) == {
        "split": "development",
        "kept_back": {"ids": ["g-12"]},
    }


def test_the_check_of_a_held_out_sheet_shows_no_cell_and_no_id(made, monkeypatch, capsys):
    questions = made[0]
    # Text meant for the note, typed into the two columns before it.
    typed = ("the fee, £3 is left out", "should be £16.06 plus fee", "")
    apart = held_out_sheet(made, monkeypatch, capsys, {"g-6": typed})
    module = counting(monkeypatch)
    read_back = ["gold_key_counts.py", str(apart), "--questions", str(questions)]

    def checked() -> str:
        monkeypatch.setattr(sys, "argv", [*read_back, "--check"])
        module.main()
        out = capsys.readouterr().out
        for hidden in (*HIDDEN, "the fee", "£3", "left out", "plus fee"):
            assert hidden not in out, hidden
        return out

    out = checked()
    # The row and the column are named, and what the cell holds is not shown.
    assert "row 1: verdict is not one of right, wrong, unsure" in out
    assert "row 1: asks_something_else is not yes, no or empty" in out
    assert "1 of 1 rows are filled in." in out
    stops(module, monkeypatch, read_back, "1 of 1 rows are filled in, and 2 cells cannot be read")
    fill(apart, {"g-6": ("", "", "the fee, £3")})
    assert "row 1: there is a note and no verdict" in checked()
    fill(apart, {"g-6": ("", "yes", "")})
    assert "row 1: asks_something_else is filled in and there is no verdict" in checked()
    # Marked as asking something else and not reworded: said by the row's number.
    fill(apart, {"g-6": ("right", "yes", "")})
    out = checked()
    assert "Every filled-in row can be read." in out and "rows 1. They are counted apart" in out
    # A development sheet's check still shows the cell and the id (the test of a
    # part-filled sheet has them), and so does the function unless it is told otherwise.
    row = {"number": "4", "id": "g-9", "verdict": "ok", "asks_something_else": "eh", "note": ""}
    assert module.problems([row]) == [
        "row 4 (g-9): verdict is 'ok', not one of right, wrong, unsure",
        "row 4 (g-9): asks_something_else is 'eh', not yes, no or empty",
    ]
    assert module.problems([row], held_out=True) == [
        "row 4: verdict is not one of right, wrong, unsure",
        "row 4: asks_something_else is not yes, no or empty",
    ]


def test_a_held_out_sheet_says_what_is_and_is_not_changed_from_it(made, monkeypatch, capsys):
    questions = made[0]
    apart = held_out_sheet(made, monkeypatch, capsys, {"g-6": ("wrong", "", "the fee")})
    module = counting(monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["gold_key_counts.py", str(apart), "--questions", str(questions)]
    )
    module.main()
    notes = json.loads(capsys.readouterr().out)["read_with"]
    assert notes[-2].startswith("This is a held-out sheet. Nothing about the agent")
    assert "a key marked wrong here stays as built" in notes[-2]
    assert "listed by its row number, its type of question" in notes[-1]
    # No sheet's count speaks of a key being put right in the facts or the generator.
    assert not any("put right" in note or "exception" in note for note in notes)


def test_the_count_says_what_the_check_cannot_catch_and_what_becomes_of_a_wrong_key(
    made, monkeypatch, capsys
):
    questions, sheet, write = made
    write_sheet(monkeypatch, capsys, write)
    fill(sheet, MARKS)
    module = counting(monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["gold_key_counts.py", str(sheet), "--questions", str(questions)]
    )
    module.main()
    notes = json.loads(capsys.readouterr().out)["read_with"]
    assert notes[: len(module.READ_WITH)] == list(module.READ_WITH)
    assert module.BLIND_SPOT in notes and module.STAYS_AS_BUILT in notes
    assert "A key built from too few facts follows from them and is still wrong" in (
        module.BLIND_SPOT
    )
    assert "a cheaper way of doing the same thing rests on a fact the key leaves out" in (
        module.BLIND_SPOT
    )
    # It says what the check does not look for, and nothing of how many keys had the fault:
    # that is not counted here.
    assert "a key marked right is not shown to be free of it" in module.BLIND_SPOT
    assert "most of" not in module.BLIND_SPOT and "have had" not in module.BLIND_SPOT
    assert "stays as it was built: the questions are not built again" in module.STAYS_AS_BUILT
    assert "given a second time with the questions left out" in module.STAYS_AS_BUILT
    # A development sheet is not a held-out one: neither held-out note is given.
    assert module.HELD_OUT not in notes and module.BY_NUMBER_ALONE not in notes


def test_no_gold_key_sheet_is_written_over_or_from_a_changed_checkout(made, monkeypatch, capsys):
    questions, sheet, write = made
    module = script("gold_key_sheet")
    monkeypatch.setattr(module.provenance, "commit", lambda: "sss")
    stops(module, monkeypatch, [*write[:-1], str(sheet.with_suffix(".txt"))], "is not a .csv file")
    for at in ("sss-changed", None):
        monkeypatch.setattr(module.provenance, "commit", lambda at=at: at)
        stops(module, monkeypatch, write, "only from a commit with nothing changed")
    assert not sheet.exists() and not sheet.with_suffix(".json").exists()
    monkeypatch.setattr(module.provenance, "commit", lambda: "sss")
    # Nothing is left to check once the blind-labelled questions are taken out.
    plain = [*write[:-6], "--wording", "--split", "development", "--out", str(sheet)]
    stops(module, monkeypatch, [*plain, "--subset", "gold_blind"], "and free to be shown")
    # A wording file that rewords none of the questions is refused, as a run refuses it.
    held_out = [*write[:-4], "--split", "held_out", "--out", str(sheet)]
    stops(module, monkeypatch, with_both(held_out, questions), "rewords none of the questions")
    # The facts shown have to be the ones the question file was built from.
    built = questions.with_name("manifest.json")
    kept_manifest = built.read_text()
    built.write_text(json.dumps({"facts_sha256": "another"}))
    stops(module, monkeypatch, write, "is not the facts folder")
    built.unlink()
    stops(module, monkeypatch, write, "is not the facts folder")
    built.write_text(kept_manifest)
    assert not sheet.exists()
    write_sheet(monkeypatch, capsys, write)
    kept = sheet.read_text(encoding="utf-8")
    stops(module, monkeypatch, write, "is already there, and is not written over")
    assert sheet.read_text(encoding="utf-8") == kept
    sheet.unlink()
    stops(module, monkeypatch, write, "gold-keys.json is already there")
    assert not sheet.exists()


def test_a_part_filled_gold_key_sheet_is_checked_and_not_counted(made, monkeypatch, capsys):
    questions, sheet, write = made
    write_sheet(monkeypatch, capsys, write)
    module = counting(monkeypatch)
    read_back = ["gold_key_counts.py", str(sheet), "--questions", str(questions)]
    monkeypatch.setattr(sys, "argv", [*read_back, "--check"])
    module.main()
    out = capsys.readouterr().out
    assert "0 of 6 rows are filled in" in out and "Still to do: rows 1 to 6." in out
    fill(sheet, {"g-1": MARKS["g-1"], "g-3": MARKS["g-3"]})
    module.main()
    out = capsys.readouterr().out
    assert "2 of 6 rows are filled in" in out and "Still to do: rows 2, 4 to 6." in out
    assert "Every filled-in row can be read." in out
    assert "Every row holds the cells the sheet was written with." in out
    assert "counted apart" not in out
    stops(module, monkeypatch, read_back, "2 of 6 rows are filled in, and 0")
    stops(module, monkeypatch, [*read_back, "--check", "--out", "x.json"], "leave --out off")
    # Cells that cannot be read are named, each with its row.
    bad = MARKS | {"g-2": ("correct", "", ""), "g-8": ("wrong", "maybe", "")}
    fill(sheet, bad, g_7={"verdict": "", "note": "a note with no verdict"})
    monkeypatch.setattr(sys, "argv", [*read_back, "--check"])
    module.main()
    out = capsys.readouterr().out
    assert "5 of 6 rows are filled in" in out
    assert "row 2 (g-2): verdict is 'correct', not one of right, wrong, unsure" in out
    assert "row 4 (g-7): there is a note and no verdict" in out
    assert "row 5 (g-8): asks_something_else is 'maybe', not yes, no or empty" in out
    stops(module, monkeypatch, read_back, "5 of 6 rows are filled in, and 3")
    # A row marked as asking something else with no verdict is not a filled-in row.
    fill(sheet, MARKS, g_7={"verdict": "", "asks_something_else": "yes", "note": ""})
    monkeypatch.setattr(sys, "argv", [*read_back, "--check"])
    module.main()
    out = capsys.readouterr().out
    assert "row 4 (g-7): asks_something_else is filled in and there is no verdict" in out
    # g-8 is marked as asking something else and is not reworded: said, and counted apart.
    assert "Marked as asking something else and not reworded" in out and "rows 5. They" in out


def test_a_damaged_gold_key_sheet_is_found_before_it_is_marked(made, monkeypatch, capsys):
    questions, sheet, write = made
    write_sheet(monkeypatch, capsys, write)
    kept = sheet.read_bytes()
    module = counting(monkeypatch)
    read_back = ["gold_key_counts.py", str(sheet), "--questions", str(questions)]

    def checked() -> str:
        monkeypatch.setattr(sys, "argv", [*read_back, "--check"])
        module.main()
        return capsys.readouterr().out

    # Read in the wrong encoding and saved again, as a program that assumes the
    # machine's own code page does: every "£" is spoilt, in the four keys that are a sum
    # of money. No row is filled in yet.
    sheet.write_text(kept.decode("utf-8").encode("utf-8").decode("cp1252"), encoding="utf-8")
    out = checked()
    assert "0 of 6 rows are filled in" in out
    assert "4 of 6 rows do not hold the cells the sheet was written with: rows 1 to 3, 5." in out
    assert "Every row holds the cells" not in out
    # One row's key changed in a part-filled sheet: named under --check, filled in or not.
    sheet.write_bytes(kept)
    fill(sheet, {"g-1": MARKS["g-1"]}, g_3={"key": "£16.30"})
    out = checked()
    assert "1 of 6 rows are filled in" in out
    assert "1 of 6 rows do not hold the cells the sheet was written with: rows 3." in out
    # Filled in to the end, it is still not counted.
    fill(sheet, MARKS, g_3={"key": "£16.30"})
    assert "6 of 6 rows are filled in" in checked()
    stops(module, monkeypatch, read_back, "1 of 6 rows do not hold the cells")


def test_filled_gold_keys_are_counted_and_the_wrong_ones_listed_with_their_reach(
    made, monkeypatch, capsys, tmp_path
):
    questions, sheet, write = made
    write_sheet(monkeypatch, capsys, write)
    fill(sheet, MARKS)
    module = counting(monkeypatch)
    out = tmp_path / "counts.json"
    read_back = ["gold_key_counts.py", str(sheet), "--questions", str(questions)]
    monkeypatch.setattr(sys, "argv", [*read_back, "--out", str(out)])
    module.main()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == result
    assert (result["rows"], result["counted_at_commit"]) == (6, "abc")
    assert result["verdicts"] == {"right": 3, "wrong": 2, "unsure": 1}
    # Of the five rows called, three are right: the unsure row is counted apart.
    right = result["key_right"]
    assert (right["count"], right["of"], right["share"]) == (3, 5, 0.6)
    assert right["interval"] == "Wilson" and right["interval_95"] == [0.2307, 0.8824]
    # g-1 and g-8 have one answer key.
    assert (right["unsure"], right["answer_keys"]) == (1, 5)
    assert result["answer_keys_marked_wrong"] == 1
    by_type = result["by_type"]
    assert sorted(by_type) == ["compute", "hand_off", "lookup", "unknown_product"]
    lookup = by_type["lookup"]
    assert (lookup["count"], lookup["of"], lookup["unsure"], lookup["answer_keys"]) == (1, 3, 0, 2)
    assert by_type["unknown_product"] == {"count": 0, "of": 0, "unsure": 1, "answer_keys": 1}
    by_expected = result["by_expected"]
    assert sorted(by_expected) == ["answer", "decline", "hand_off"]
    assert (by_expected["answer"]["count"], by_expected["answer"]["of"]) == (2, 4)
    assert (by_expected["hand_off"]["count"], by_expected["hand_off"]["of"]) == (1, 1)
    # Of the one reworded row, one is marked as asking something else. A "no" is not one,
    # and g-10 is not reworded. g-8 is marked so and is not reworded: counted apart.
    elsewhere = result["reworded_rows_marked_as_asking_something_else"]
    assert (elsewhere["count"], elsewhere["of"]) == (1, 1)
    assert result["rows_not_reworded_marked_as_asking_something_else"] == {
        "count": 1,
        "of": 5,
        "ids": ["g-8"],
    }
    wrong, unsure = result["to_put_right"]["wrong"], result["to_put_right"]["unsure"]
    # A verdict typed "Wrong" is listed as well as counted.
    assert [row["id"] for row in wrong] == ["g-1", "g-8"]
    assert [row["asks_something_else"] for row in wrong] == [False, True]
    assert wrong[0] == {
        "number": "1",
        "id": "g-1",
        "type": "lookup",
        "expected": "answer",
        "answer_key": "lookup:plan-1",
        "key": "£16.01",
        "asks_something_else": False,
        "note": "adds the setup fee",
        # g-1 and g-8 in development; g-9 is held-out and not gold, counted and not shown.
        "questions_with_this_answer_key": {"development": 2, "held_out": 1},
    }
    assert [(row["id"], row["note"]) for row in unsure] == [
        ("g-7", "Peru may be priced as unlisted")
    ]
    assert unsure[0]["questions_with_this_answer_key"] == {"development": 1}
    # No text of a question that is not in the sheet is in the output.
    text = out.read_text(encoding="utf-8")
    assert "plan 9" not in text and "plan 6" not in text and "g-9" not in text
    assert result["made_from"]["rows"] == 6 and "row" not in result["made_from"]
    # The two rows kept back when the sheet was written are said beside the count.
    assert len(result["read_with"]) == len(module.READ_WITH) + 1
    assert "numpy" in result["worked_out_with"]
    assert result["read_with"][-1].startswith("2 gold questions of this split were kept back")
    stops(module, monkeypatch, sys.argv, "is already there, and is not written over")
    stops(module, monkeypatch, [*read_back, "--out", str(sheet)], "is not written over")
    record_file = sheet.with_suffix(".json")
    stops(module, monkeypatch, [*read_back, "--out", str(record_file)], "is not written over")
    # A sheet written from a changed checkout cannot be written again, so its count is not kept.
    record = json.loads(record_file.read_text())
    record_file.write_text(json.dumps(record | {"commit": "sss-changed"}))
    stops(module, monkeypatch, [*read_back, "--out", str(tmp_path / "late.json")], "The sheet")
    record_file.write_text(json.dumps(record))
    # Without --out the count is printed from any checkout; with it, only from a commit.
    for at in ("abc-changed", None):
        late = counting(monkeypatch, at)
        monkeypatch.setattr(sys, "argv", read_back)
        late.main()
        assert json.loads(capsys.readouterr().out)["counted_at_commit"] == at
        stops(late, monkeypatch, [*read_back, "--out", str(tmp_path / "late.json")], "This code")
    assert not (tmp_path / "late.json").exists()


def test_a_gold_key_sheet_that_no_longer_matches_its_record_is_not_counted(
    made, monkeypatch, capsys
):
    questions, sheet, write = made
    write_sheet(monkeypatch, capsys, write)
    fill(sheet, MARKS)
    kept = sheet.read_bytes()
    module = counting(monkeypatch)
    read_back = ["gold_key_counts.py", str(sheet), "--questions", str(questions)]
    # A copy made and saved elsewhere, with other line ends, is still the sheet.
    monkeypatch.setattr(sys, "argv", read_back)
    module.main()
    assert json.loads(capsys.readouterr().out)["rows"] == 6
    for column, value in (("key", "£16.99"), ("rests_on", "plan.p1.x = 1"), ("question", "Why?")):
        fill(sheet, MARKS, g_1={column: value})
        stops(module, monkeypatch, read_back, "1 of 6 rows do not hold the cells .* rows 1\\.")
        sheet.write_bytes(kept)
    for column in ("as_asked", "expected"):
        fill(sheet, MARKS, g_3={column: "changed"})
        stops(module, monkeypatch, read_back, "1 of 6 rows do not hold the cells .* rows 3\\.")
        sheet.write_bytes(kept)
    # Two rows with their ids swapped, and a row lost or repeated.
    fill(sheet, MARKS, g_1={"id": "g-2"}, g_2={"id": "g-1"})
    stops(module, monkeypatch, read_back, "2 of 6 rows do not hold the cells .* rows 1 to 2\\.")
    sheet.write_bytes(kept)
    # A row whose id the sheet was not written with.
    fill(sheet, MARKS, g_1={"id": "g-99"})
    stops(module, monkeypatch, read_back, "1 of 6 rows do not hold the cells .* rows 1\\.")
    sheet.write_bytes(kept)
    rows = read(sheet)
    # A row lost, a row added, and a row put in the place of another: the count of rows
    # is then as it was, and every row left is one the sheet was written with.
    for changed in (rows[:-1], [*rows, rows[0]], [rows[0], rows[0], *rows[2:]]):
        with sheet.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(changed)
        stops(module, monkeypatch, read_back, "A row has been added, removed or repeated")
    sheet.write_bytes(kept)
    # Another question file than the sheet was written from.
    questions.write_text(questions.read_text() + json.dumps(question(11)) + "\n")
    stops(module, monkeypatch, read_back, "is not the question file the sheet was written from")
    record = sheet.with_suffix(".json")
    record.unlink()
    stops(module, monkeypatch, read_back, "gold-keys.json is not there")


def counts_file(folder: Path, name: str, sheet: str, **changes) -> Path:
    """A file of counts as the script writes it, for a sheet of 10 rows with 2 marked wrong."""
    wrong = [
        {"number": "3", "id": "g-3", "answer_key": "trip:Peru:plan-1:7", "key": "£35", "note": "n"},
        {"number": "8", "id": "g-8", "answer_key": "lookup:plan-8", "key": "£8", "note": ""},
    ]
    held = {
        "sheet": sheet,
        "read_with": ["a note"],
        "sheet_sha256": f"hash of {sheet}",
        "made_from": {"commit": "sss", "split": "development", "rows": 10, "already_in": {}},
        "counted_at_commit": "abc",
        "rows": 10,
        "verdicts": {"right": 7, "wrong": 2, "unsure": 1},
        "key_right": {"count": 7, "of": 9, "unsure": 1, "answer_keys": 9},
        "answer_keys_marked_wrong": 2,
        "to_put_right": {"wrong": wrong, "unsure": []},
    } | changes
    file = folder / name
    file.write_text(json.dumps(held), encoding="utf-8")
    return file


def held_out_counts(folder: Path, name: str = "held-out.json") -> Path:
    """A count of a held-out sheet: its wrong rows carry the first part of the id alone."""
    return counts_file(
        folder,
        name,
        "gold-keys-held-out.csv",
        made_from={"commit": "sss", "split": "held_out", "rows": 4},
        rows=4,
        verdicts={"right": 3, "wrong": 1},
        key_right={"count": 3, "of": 4, "unsure": 0, "answer_keys": 4},
        answer_keys_marked_wrong=1,
        to_put_right={
            "wrong": [{"number": "2", "type": "compute", "answer_key_prefix": "trip"}],
            "unsure": [],
        },
    )


def add_up(module, monkeypatch, capsys, *command: str) -> dict:
    monkeypatch.setattr(sys, "argv", ["gold_key_counts.py", "--sum", *command])
    module.main()
    return json.loads(capsys.readouterr().out)


def test_counts_of_several_sheets_are_added_with_each_files_own_beside_the_total(
    monkeypatch, capsys, tmp_path
):
    module = counting(monkeypatch)
    first = counts_file(tmp_path, "first.json", "gold-keys.csv")
    second = counts_file(
        tmp_path,
        "second.json",
        "gold-keys-2.csv",
        made_from={"commit": "sss", "split": "development", "rows": 3, "already_in": {"a": 10}},
        rows=3,
        verdicts={"right": 2, "wrong": 1},
        key_right={"count": 2, "of": 3, "unsure": 0, "answer_keys": 3},
        answer_keys_marked_wrong=1,
        to_put_right={"wrong": [{"number": "1", "answer_key": "trip:Chile:plan-2:3"}]},
    )
    out = tmp_path / "kept" / "sum.json"
    result = add_up(module, monkeypatch, capsys, str(first), str(second), "--out", str(out))
    assert json.loads(out.read_text(encoding="utf-8")) == result
    assert result["sum_of"] == ["first.json", "second.json"]
    assert result["summed_at_commit"] == "abc" and result["read_with"] == list(module.SUMMED)
    assert result["each"][0] == {
        "counts": "first.json",
        "counts_sha256": file_hash(first),
        "sheet": "gold-keys.csv",
        "sheet_sha256": "hash of gold-keys.csv",
        "split": "development",
        "counted_at_commit": "abc",
        "rows": 10,
        "right": 7,
        "wrong": 2,
        "unsure": 1,
        "answer_keys": 9,
        "answer_keys_marked_wrong": 2,
        "wrong_by_answer_key_prefix": {"lookup": 1, "trip": 1},
        # No sheet of that name is in the folder of the count.
        "sheet_beside_the_count": module.NOT_COMPARED,
    }
    # A verdict no row was given is a count of none.
    assert (result["each"][1]["unsure"], result["each"][1]["counts_sha256"]) == (
        0,
        file_hash(second),
    )
    assert result["total"] == {
        "sheets": 2,
        "rows": 13,
        "right": 9,
        "wrong": 3,
        "unsure": 1,
        "answer_keys": 12,
        "answer_keys_marked_wrong": 3,
        "wrong_by_answer_key_prefix": {"lookup": 1, "trip": 2},
    }
    assert result["by_split"] == {"development": result["total"]}
    # The sheets are counted apart and added, and the sum is no share and has no interval.
    notes = result["read_with"]
    assert "marked at different times, each is counted by itself" in notes[0]
    assert notes[1].startswith("No share and no interval is given for the sum.")
    assert "a key that two sheets hold is counted in each" in notes[2]
    assert module.BLIND_SPOT in notes and module.STAYS_AS_BUILT in notes
    figures = json.dumps({k: v for k, v in result.items() if k != "read_with"})
    assert "share" not in figures and "interval" not in figures
    # Of a key marked wrong only the first part of its id is carried: no value, no note.
    for hidden in ("Peru", "Chile", "plan-8", "£35", "£8", '"n"', "g-3"):
        assert hidden not in figures, hidden
    stops(module, monkeypatch, sys.argv, "is already there, and is not written over")


def test_a_count_of_a_held_out_sheet_is_added_by_its_figures_alone(monkeypatch, capsys, tmp_path):
    module = counting(monkeypatch)
    first = counts_file(tmp_path, "first.json", "gold-keys.csv")
    held_out = held_out_counts(tmp_path)
    result = add_up(module, monkeypatch, capsys, str(first), str(held_out))
    assert result["read_with"] == [*module.SUMMED, module.FIGURES_ALONE]
    assert result["each"][1]["wrong_by_answer_key_prefix"] == {"trip": 1}
    assert result["total"]["wrong_by_answer_key_prefix"] == {"lookup": 1, "trip": 2}
    assert (result["total"]["rows"], result["total"]["right"]) == (14, 10)
    assert list(result["by_split"]) == ["development", "held_out"]
    assert result["by_split"]["held_out"] == {
        "sheets": 1,
        "rows": 4,
        "right": 3,
        "wrong": 1,
        "unsure": 0,
        "answer_keys": 4,
        "answer_keys_marked_wrong": 1,
        "wrong_by_answer_key_prefix": {"trip": 1},
    }
    # A count written before the held-out output left the values out still holds them.
    # They are not carried into the sum.
    older = counts_file(
        tmp_path,
        "older.json",
        "gold-keys-held-out.csv",
        made_from={"commit": "sss", "split": "held_out", "rows": 10},
    )
    text = json.dumps(add_up(module, monkeypatch, capsys, str(first), str(older)))
    assert "Peru" not in text and "£35" not in text and '"n"' not in text


def test_a_sum_refuses_what_is_not_a_count_a_file_twice_and_two_counts_of_a_sheet(
    monkeypatch, capsys, tmp_path
):
    module = counting(monkeypatch)
    first = counts_file(tmp_path, "first.json", "gold-keys.csv")
    second = counts_file(tmp_path, "second.json", "gold-keys-2.csv", sheet_sha256="other")
    second.write_text(second.read_text().replace('"already_in": {}', '"already_in": {"a": 1}'))

    def refused(*command: str, message: str) -> None:
        stops(module, monkeypatch, ["gold_key_counts.py", "--sum", *command], message)

    refused(str(first), message="adds two or more files of counts")
    refused(str(first), str(first), message="A file is given to --sum twice")
    copy = tmp_path / "copy.json"
    copy.write_bytes(first.read_bytes())
    refused(str(first), str(copy), message="copy.json and first.json are one file under two names")
    # The same sheet counted before and after a mark was changed, under two file names.
    later = counts_file(tmp_path, "later.json", "gold-keys.csv", sheet_sha256="marked again")
    refused(
        str(first),
        str(second),
        str(later),
        message="later.json and first.json are both counts of the sheet gold-keys.csv",
    )
    # And under another sheet name, with the record of the same sheet.
    renamed = counts_file(tmp_path, "renamed.json", "a-copy.csv", sheet_sha256="marked again")
    refused(str(first), str(renamed), message="renamed.json and first.json are both counts")
    refused(str(first), str(tmp_path / "none.json"), message="none.json is not there")
    # Not a count of this script's: other JSON, no JSON, a sum, and figures that do not add up.
    for name, held in (
        ("other.json", '{"rows": 3}'),
        ("list.json", "[1, 2]"),
        ("words.json", "not json"),
        ("sum.json", json.dumps(add_up(module, monkeypatch, capsys, str(first), str(second)))),
    ):
        (tmp_path / name).write_text(held)
        refused(str(first), str(tmp_path / name), message=f"{name} is not a count written by this")
    short = counts_file(tmp_path, "short.json", "gold-keys-3.csv", rows=11)
    refused(str(first), str(short), message="short.json is not a count written by this script")
    fewer = counts_file(tmp_path, "fewer.json", "gold-keys-3.csv", to_put_right={"wrong": []})
    refused(str(first), str(fewer), message="fewer.json is not a count written by this script")
    words = counts_file(tmp_path, "words-in.json", "gold-keys-3.csv", rows="10")
    refused(str(first), str(words), message="words-in.json is not a count written by this script")
    # Fields that are text in a count of this script's and are something else here: the
    # commit, the sheet's name and hash, and the id of a key marked wrong.
    wrong = {"number": "3", "answer_key": "trip:Peru:plan-1:7"}
    for name, changes in (
        ("commit-as-a-record.json", {"counted_at_commit": {"at": "abc"}}),
        ("commit-as-a-number.json", {"counted_at_commit": 7}),
        ("no-commit-text.json", {"counted_at_commit": ""}),
        ("sheet-as-a-list.json", {"sheet": ["gold-keys-3.csv"]}),
        ("no-sheet-hash.json", {"sheet_sha256": None}),
        ("sheet-elsewhere.json", {"sheet": "../gold-keys-3.csv"}),
        ("id-as-a-number.json", {"to_put_right": {"wrong": [wrong, wrong | {"answer_key": 8}]}}),
        # Under the name a held-out count gives the first part of the id, a sentence.
        (
            "a-note-for-a-kind.json",
            {
                "to_put_right": {
                    "wrong": [wrong, {"answer_key_prefix": "a whole sentence of note text"}]
                }
            },
        ),
        ("no-kind.json", {"to_put_right": {"wrong": [wrong, {"answer_key_prefix": None}]}}),
    ):
        odd = counts_file(tmp_path, name, **({"sheet": "gold-keys-3.csv"} | changes))
        refused(str(first), str(odd), message=f"{name} is not a count written by this script")
    # Both forms of a key marked wrong go through the same reading: a whole id given
    # under the held-out name is still cut at its first colon.
    whole = [wrong, {"answer_key_prefix": "lookup:plan-8"}]
    third = {"commit": "sss", "split": "development", "rows": 10, "already_in": {"a": 10}}
    cut = counts_file(
        tmp_path, "cut.json", "gold-keys-3.csv", made_from=third, to_put_right={"wrong": whole}
    )
    summed = add_up(module, monkeypatch, capsys, str(first), str(cut))
    assert summed["each"][1]["wrong_by_answer_key_prefix"] == {"lookup": 1, "trip": 1}
    assert "plan-8" not in json.dumps(summed) and "Peru" not in json.dumps(summed)
    # A sum is of counts already written: it takes no sheet, and has nothing to check.
    stops(
        module,
        monkeypatch,
        ["gold_key_counts.py", "sheet.csv", "--sum", str(first), str(second)],
        "leave the sheet and --check off",
    )
    stops(
        module,
        monkeypatch,
        ["gold_key_counts.py", "--check", "--sum", str(first), str(second)],
        "leave the sheet and --check off",
    )
    stops(module, monkeypatch, ["gold_key_counts.py"], "Give the sheet to count, or --sum")


def test_a_sum_is_kept_only_where_it_and_every_count_in_it_are_from_a_commit(
    monkeypatch, capsys, tmp_path
):
    first = counts_file(tmp_path, "first.json", "gold-keys.csv")
    second = counts_file(tmp_path, "second.json", "gold-keys-2.csv", made_from={"split": "x"})
    out = tmp_path / "sum.json"
    command = ["gold_key_counts.py", "--sum", str(first), str(second)]
    for at in ("abc-changed", None):
        late = counting(monkeypatch, at)
        # Printed from any checkout, and kept only from a commit.
        monkeypatch.setattr(sys, "argv", command)
        late.main()
        assert json.loads(capsys.readouterr().out)["summed_at_commit"] == at
        stops(late, monkeypatch, [*command, "--out", str(out)], "This code is not from a commit")
    module = counting(monkeypatch)
    for at in ("abc-changed", None):
        third = {"commit": "sss", "split": "development", "rows": 10, "already_in": {"a": 10}}
        printed = counts_file(
            tmp_path, "printed.json", "gold-keys-3.csv", counted_at_commit=at, made_from=third
        )
        stops(
            module,
            monkeypatch,
            [*command, str(printed), "--out", str(out)],
            "printed.json is not from a commit with nothing changed",
        )
    assert not out.exists()
    # Neither a count that is added nor the sheet's own files are written over.
    stops(module, monkeypatch, [*command, "--out", str(first)], "is not written over")
    # A count printed outside a checkout holds no commit: it is added, and the sum is
    # not kept.
    loose = counts_file(
        tmp_path, "loose.json", "gold-keys-4.csv", counted_at_commit=None, made_from=third
    )
    monkeypatch.setattr(sys, "argv", [*command, str(loose)])
    module.main()
    assert json.loads(capsys.readouterr().out)["each"][2]["counted_at_commit"] is None


def test_each_count_of_a_sum_is_checked_by_itself_and_two_of_one_name_are_refused(
    monkeypatch, capsys, tmp_path
):
    module = counting(monkeypatch)
    out = tmp_path / "sum.json"
    for folder in ("a", "b", "c"):
        (tmp_path / folder).mkdir()
    # Two files of one name in two folders, the first counted from a changed checkout.
    # Named by file name alone, the second would stand in for the first.
    changed = counts_file(
        tmp_path / "a", "counts.json", "gold-keys.csv", counted_at_commit="abc-changed"
    )
    other = {"commit": "sss", "split": "development", "rows": 10, "already_in": {"a": 10}}
    clean = counts_file(tmp_path / "b", "counts.json", "gold-keys-2.csv", made_from=other)
    one_name = "2 of the files given to --sum are called counts.json"
    command = ["gold_key_counts.py", "--sum", str(changed), str(clean)]
    stops(module, monkeypatch, [*command, "--out", str(out)], one_name)
    stops(module, monkeypatch, command, one_name)
    stops(module, monkeypatch, ["gold_key_counts.py", "--sum", str(clean), str(changed)], one_name)
    assert not out.exists()
    # Under names of their own, the count from the changed checkout is found wherever it
    # is in the order, and named.
    first = counts_file(
        tmp_path / "a", "first.json", "gold-keys.csv", counted_at_commit="abc-changed"
    )
    second = counts_file(tmp_path / "b", "second.json", "gold-keys-2.csv", made_from=other)
    third = counts_file(
        tmp_path / "c", "third.json", "gold-keys-3.csv", made_from=other | {"rows": 9}
    )
    for order in ((first, second, third), (second, first, third), (third, second, first)):
        command = ["gold_key_counts.py", "--sum", *map(str, order)]
        stops(
            module,
            monkeypatch,
            [*command, "--out", str(out)],
            "first.json is not from a commit with nothing changed, so the sum could not",
        )
        # Without --out it is printed, with each count's own commit beside its figures.
        monkeypatch.setattr(sys, "argv", command)
        module.main()
        printed = json.loads(capsys.readouterr().out)
        assert {part["counts"]: part["counted_at_commit"] for part in printed["each"]} == {
            "first.json": "abc-changed",
            "second.json": "abc",
            "third.json": "abc",
        }
    assert not out.exists()
    # With every count from a commit the sum is kept.
    kept = add_up(module, monkeypatch, capsys, str(second), str(third), "--out", str(out))
    assert kept["sum_of"] == ["second.json", "third.json"] and out.exists()


def test_a_sum_refuses_a_count_whose_sheet_has_been_changed_since(monkeypatch, capsys, tmp_path):
    module = counting(monkeypatch)
    sheet = tmp_path / "gold-keys.csv"
    sheet.write_text("number,id,verdict\n1,g-1,right\n", encoding="utf-8")
    first = counts_file(tmp_path, "first.json", "gold-keys.csv", sheet_sha256=file_hash(sheet))
    other = {"commit": "sss", "split": "development", "rows": 10, "already_in": {"a": 10}}
    second = counts_file(tmp_path, "second.json", "gold-keys-2.csv", made_from=other)
    # The first count's sheet is beside it and is the sheet that was counted. The second's
    # is not there: nothing is compared, and the sum says so.
    result = add_up(module, monkeypatch, capsys, str(first), str(second))
    assert [part["sheet_beside_the_count"] for part in result["each"]] == [
        module.AS_COUNTED,
        module.NOT_COMPARED,
    ]
    assert module.AS_COUNTED == "there, with the hash the count holds"
    assert "may be of the sheet as it was" in module.NOT_COMPARED
    note = next(note for note in result["read_with"] if "`sheet_beside_the_count`" in note)
    assert "A count whose sheet has been changed since is refused" in note
    assert "Where the sheet is not there nothing was compared" in note
    # Nothing of the sheet is carried into the sum: its hash alone is taken.
    assert "g-1" not in json.dumps(result)
    # A mark is changed after the count was made: the count is of the sheet as it was.
    sheet.write_text("number,id,verdict\n1,g-1,wrong\n", encoding="utf-8")
    out = tmp_path / "sum.json"
    for command in ((str(first), str(second)), (str(second), str(first), "--out", str(out))):
        stops(
            module,
            monkeypatch,
            ["gold_key_counts.py", "--sum", *command],
            "first.json is a count of the sheet gold-keys.csv as it was: the sheet beside "
            "it has been changed since it was counted",
        )
    assert not out.exists()
    # Counted again, the count is added.
    again = counts_file(tmp_path, "again.json", "gold-keys.csv", sheet_sha256=file_hash(sheet))
    result = add_up(module, monkeypatch, capsys, str(again), str(second))
    assert result["each"][0]["sheet_beside_the_count"] == module.AS_COUNTED
