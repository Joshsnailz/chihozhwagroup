"""Rewording: what must survive, the near misses, and the two model calls against a stand-in."""

import argparse
import hashlib
import json
from pathlib import Path

import httpx
import pytest

from chihozhwagroup import rewording
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.questions import build
from chihozhwagroup.rewording import Catalogue, missing_slots, options_for, pick, reword, sample

FACTS = Path(__file__).parent.parent / "facts"


@pytest.fixture(scope="module")
def catalogue() -> Catalogue:
    return Catalogue(FACTS)


@pytest.fixture(scope="module")
def rows(tmp_path_factory) -> list[dict]:
    out = tmp_path_factory.mktemp("questions")
    build(FACTS, out)
    return rewording.read_rows(out / "retrieval.jsonl")


def replies(texts: list[str], seen: list[dict] | None = None) -> httpx.MockTransport:
    """A stand-in for Ollama that gives the next text to each request."""
    waiting = list(texts)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        chunks = [
            {"message": {"role": "assistant", "content": waiting.pop(0)}, "done": False},
            {
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 50,
                "eval_count": 5,
            },
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return httpx.MockTransport(handler)


def first(rows: list[dict], kind: str, containing: str = "") -> dict:
    return next(r for r in rows if r["type"] == kind and containing in r["plain"])


def test_product_names_and_numbers_are_slots_and_policy_names_are_not(catalogue, rows):
    compare = first(rows, "compare", "5G coverage")
    slots = catalogue.slots(compare)
    assert "5" in slots
    assert len([s for s in slots if not s.isdigit()]) == 2
    for row in rows:
        if row["type"] == "lookup" and row["entities"][0].startswith("policy."):
            name = catalogue.names[row["entities"][0]]
            assert name not in catalogue.slots(row) or name == rewording.small(name)


def test_every_slot_is_in_the_plain_wording(catalogue, rows):
    for row in rows[:2000]:
        assert missing_slots(row["plain"], catalogue.slots(row)) == []


def test_a_dropped_name_or_number_is_reported():
    slots = ["Orbit Max", "Peru", "3"]
    assert missing_slots("3 days in peru on orbit max?", slots) == []
    assert missing_slots("a few days in Peru on Orbit Max?", slots) == ["3"]
    assert missing_slots("13 days in Peru on Orbit?", slots) == ["Orbit Max", "3"]


def test_short_forms_number_words_and_reordered_names_count_as_kept():
    assert missing_slots("off to the UAE for five days", ["United Arab Emirates", "5"]) == []
    assert missing_slots("a 20GB Data Boost", ["Data Boost 20 GB"]) == []
    assert missing_slots("going to use it for business", ["United States"]) == ["United States"]


def test_a_name_the_original_does_not_have_is_an_intruder(catalogue, rows):
    row = first(rows, "compare", "5G coverage")
    other = next(name for name in catalogue.products if name.lower() not in row["plain"].lower())
    assert catalogue.intruders(row["plain"], row) == []
    assert catalogue.intruders(f"is {other.lower()} any good there?", row) == [other]
    assert catalogue.intruders("which is better with Orbit in [town]?", row) == ["[", "Orbit"]


def test_the_question_turned_round_is_one_of_the_near_misses(catalogue, rows):
    row = first(rows, "history", "before")
    assert rewording.opposite(row["plain"]) == row["plain"].replace("before", "after", 1)
    options, _ = options_for(catalogue, row)
    assert rewording.opposite(row["plain"]) in options
    assert rewording.opposite("How much is it a month?") is None


def test_options_hold_the_original_once_and_four_different_questions(catalogue, rows):
    for kind in ("lookup", "compare", "compute", "eligibility", "procedure", "history"):
        row = first(rows, kind)
        options, original = options_for(catalogue, row)
        assert len(options) == len(set(options)) == 5
        assert options[original - 1] == row["plain"]
        assert options_for(catalogue, row) == (options, original)


def test_a_rewording_that_loses_a_slot_is_tried_again_with_another_seed(catalogue, rows):
    row = first(rows, "compare", "5G coverage")
    a, b = (s for s in catalogue.slots(row) if not s.isdigit())
    seen: list[dict] = []
    texts = [
        json.dumps({"message": f"is 5g better in {a}?"}),
        json.dumps({"message": f"5g signal, {a.lower()} or {b.lower()}, which wins?"}),
    ]
    client = OllamaClient("writer", num_ctx=4096, temperature=0.7, transport=replies(texts, seen))
    record = reword(client, catalogue, row)
    assert record["attempts"] == 2
    assert record["missing_slots"] == []
    assert record["text"].endswith("which wins?")
    assert seen[0]["options"]["seed"] != seen[1]["options"]["seed"]
    # The writer is shown the plain wording and the voice, and never a document.
    assert row["plain"] in seen[0]["messages"][-1]["content"]
    assert record["voice"] in seen[0]["messages"][-1]["content"]


def test_a_rewording_that_never_keeps_its_slots_is_recorded_as_failed(catalogue, rows):
    row = first(rows, "compare", "5G coverage")
    texts = [json.dumps({"message": "which is better?"})] * rewording.ATTEMPTS
    client = OllamaClient("writer", num_ctx=4096, transport=replies(texts))
    record = reword(client, catalogue, row)
    assert record["attempts"] == rewording.ATTEMPTS
    assert record["missing_slots"]


def test_the_checker_answers_with_an_option_number_or_minus_one():
    options = ["a?", "b?", "c?", "d?", "e?"]
    seen: list[dict] = []
    client = OllamaClient("checker", num_ctx=4096, transport=replies(['{"choice": 4}'], seen))
    assert pick(client, "message", options) == 4
    assert seen[0]["format"]["properties"]["choice"]["enum"] == [0, 1, 2, 3, 4, 5]
    assert "4. d?" in seen[0]["messages"][-1]["content"]
    client = OllamaClient("checker", num_ctx=4096, transport=replies(["not json"]))
    assert pick(client, "message", options) == -1


def test_the_pilot_sample_has_every_type_and_both_splits_and_is_repeatable(rows):
    chosen = sample(rows, 200, seed=1)
    assert 190 <= len(chosen) <= 200
    assert {r["type"] for r in chosen} == set(rewording.PILOT_MIX)
    held_out = sum(1 for r in chosen if r["split"] == "held_out")
    assert 0.25 <= held_out / len(chosen) <= 0.35
    assert [r["id"] for r in chosen] == [r["id"] for r in sample(rows, 200, seed=1)]


def test_only_the_questions_to_decline_are_chosen_when_asked_for(tmp_path):
    kinds = [("lookup", "answer"), ("unknown_product", "decline"), ("hand_off", "hand_off")]
    (tmp_path / "generation.jsonl").write_text(
        "".join(
            json.dumps({"id": f"q-{i}", "type": kind, "expected": expected, "subsets": []}) + "\n"
            for i, (kind, expected) in enumerate(kinds)
        )
    )
    asked = argparse.Namespace(
        questions=tmp_path, set="generation.jsonl", subset=None, expected=None, sample=0, seed=1
    )
    assert [r["id"] for r in rewording.to_reword(asked)] == ["q-0", "q-1"]
    asked.expected = "decline"
    assert [r["id"] for r in rewording.to_reword(asked)] == ["q-1"]


def test_writing_stops_when_the_options_leave_no_question(tmp_path):
    (tmp_path / "retrieval.jsonl").write_text(
        json.dumps({"id": "q-0", "type": "lookup", "expected": "answer", "subsets": []}) + "\n"
    )
    asked = argparse.Namespace(
        questions=tmp_path, set="retrieval.jsonl", subset=None, expected="decline", sample=0, seed=1
    )
    with pytest.raises(SystemExit, match="No question in retrieval.jsonl"):
        rewording.to_reword(asked)


def test_checking_and_applying_stop_when_given_another_set_than_was_written(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    decline = {"id": "q-1", "type": "unknown_product", "expected": "decline", "plain": "x"}
    (tmp_path / "generation.jsonl").write_text(json.dumps(decline) + "\n")
    (tmp_path / "retrieval.jsonl").write_text(json.dumps(decline | {"id": "q-2"}) + "\n")
    made = {"id": "q-1", "text": "y", "voice": "plain", "missing_slots": [], "added": []}
    made |= {"split": "development", "type": "unknown_product", "attempts": 1, "seconds": 1.0}
    (out / "rewordings.jsonl").write_text(json.dumps(made) + "\n")
    checked = {"id": "q-1", "picked": 0, "original": 0, "picked_for_original": 0}
    (out / "checks.jsonl").write_text(json.dumps(checked) + "\n")
    args = argparse.Namespace(questions=tmp_path, set="retrieval.jsonl", out=out, facts=FACTS)
    for step in (rewording.check, rewording.apply):
        with pytest.raises(SystemExit, match="1 of the 1 rewordings .* not in retrieval.jsonl"):
            step(args)
    assert not (out / "check.json").exists()
    assert not (out / "reworded.jsonl").exists()
    args.set = "generation.jsonl"
    assert list(rewording.questions_of(args, [made])) == ["q-1"]
    # Applying leaves a record of what it was made from, and applying again after the
    # questions were rebuilt replaces it.
    rewording.apply(args)
    first = json.loads((out / "apply.json").read_text())
    assert set(first["inputs"]) == {"questions", "rewordings", "checks"}
    assert first["settings"] == {"accepted": 1}
    (tmp_path / "generation.jsonl").write_text(json.dumps(decline | {"answer_text": "x"}) + "\n")
    rewording.apply(args)
    again = json.loads((out / "apply.json").read_text())
    assert again["inputs"]["questions"] != first["inputs"]["questions"]
    assert again["inputs"]["rewordings"] == first["inputs"]["rewordings"]


def test_a_name_the_company_does_not_have_is_a_slot_of_its_question(catalogue):
    row = {
        "type": "unknown_product",
        "key": "unknown-phone:Ardent Lite",
        "plain": "How much storage does the Ardent Lite have?",
        "entities": [],
        "needs": [],
    }
    assert catalogue.slots(row) == ["Ardent Lite"]
    assert missing_slots("How much space is on that Ardent phone?", catalogue.slots(row))
    town = row | {
        "key": "unknown-town:Stoke-on-Trent",
        "plain": "Can I get fibre in Stoke-on-Trent?",
    }
    assert catalogue.slots(town) == ["Stoke-on-Trent"]
    scope = row | {
        "type": "out_of_scope",
        "key": "out-of-scope:Are you hiring?",
        "plain": "Are you hiring?",
    }
    assert catalogue.slots(scope) == []


def test_summary_counts_a_question_as_accepted_only_when_both_checks_pass():
    def made(i: str, missing: list[str]) -> dict:
        return {
            "id": i,
            "type": "lookup",
            "split": "development",
            "text": "x",
            "missing_slots": missing,
            "added": [],
            "attempts": 1,
            "seconds": 2.0,
        }

    def checked(i: str, picked: int) -> dict:
        return {"id": i, "original": 2, "picked": picked, "picked_for_original": 2}

    result = rewording.summary(
        [made("a", []), made("b", []), made("c", ["3"]), made("d", [])],
        [checked("a", 2), checked("b", 0), checked("c", 2), checked("d", 2)],
    )["all"]
    assert result["accepted"] == 0.5
    assert result["kept_every_slot"] == 0.75
    assert result["round_trip_picked_the_original"] == 0.75
    assert result["round_trip_on_the_unchanged_original"] == 1.0


def test_the_check_records_how_the_checker_was_asked(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    decline = {"id": "q-1", "type": "unknown_product", "expected": "decline", "plain": "x"}
    (tmp_path / "generation.jsonl").write_text(json.dumps(decline) + "\n")
    # A rewording that lost a slot is turned down in code, so the checker is never asked.
    made = {"id": "q-1", "text": "y", "missing_slots": ["x"], "added": []}
    (out / "rewordings.jsonl").write_text(json.dumps(made) + "\n")
    monkeypatch.setattr(rewording, "digest_of", lambda model, url: "d")
    monkeypatch.setattr(rewording.provenance, "environment", lambda url, models: {"python": "3"})
    args = argparse.Namespace(
        questions=tmp_path,
        set="generation.jsonl",
        out=out,
        facts=FACTS,
        checker="checker",
        base_url="http://localhost:1",
    )
    rewording.check(args)
    record = json.loads((out / "check.json").read_text())
    assert record["settings"] == {
        "num_ctx": rewording.NUM_CTX,
        "temperature": 0.0,
        "seed": 0,
        "max_reply_tokens": rewording.CHECKER_REPLY_TOKENS,
        "system_prompt_sha256": hashlib.sha256(rewording.CHECKER_SYSTEM.encode()).hexdigest(),
    }
    assert record["inputs"]["facts"] == rewording.provenance.file_hash(FACTS)


def test_the_write_step_records_the_facts_it_reads_the_slots_from(tmp_path, monkeypatch, rows):
    out = tmp_path / "out"
    out.mkdir()
    row = next(r for r in rows if r["type"] == "lookup")
    (tmp_path / "retrieval.jsonl").write_text(json.dumps(row) + "\n")
    # The one question is already written, so the writer is never asked.
    (out / "rewordings.jsonl").write_text(json.dumps({"id": row["id"], "text": "y"}) + "\n")
    monkeypatch.setattr(rewording, "digest_of", lambda model, url: "d")
    monkeypatch.setattr(rewording.provenance, "environment", lambda url, models: {"python": "3"})
    args = argparse.Namespace(
        questions=tmp_path, set="retrieval.jsonl", subset=None, expected=None, sample=0,
        seed=1, out=out, facts=FACTS, writer="writer", base_url="http://localhost:1",
    )  # fmt: skip
    rewording.write(args)
    record = json.loads((out / "write.json").read_text())
    assert record["inputs"] == {
        "questions": rewording.provenance.file_hash(tmp_path / "retrieval.jsonl"),
        "facts": rewording.provenance.file_hash(FACTS),
    }
