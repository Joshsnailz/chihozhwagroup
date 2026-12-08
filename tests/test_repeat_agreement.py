"""Two runs of one configuration, set beside each other reply by reply."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"
SETTINGS = {"model": "subject", "prompt": "baseline", "retriever": "keyword", "num_ctx": 8192}
SETTINGS |= {"top_k": 5, "seed": 0, "subset": "smoke", "limit": 0}
DOCUMENTS = ["plans/a.md", "plans/b.md"]


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def question(number: int, **changes) -> dict:
    return {
        "id": f"r-{number}",
        "text": f"what does plan {number} cost",
        "answer": 1600 + number,
        "answer_text": f"£16.{number:02d}",
        "expected": "answer",
        "type": "lookup",
        "split": "development",
        "key": f"lookup:plan-{number}",
        "needs": [],
        "subsets": ["smoke"],
    } | changes


def row(number: int, reply: str, **changes) -> dict:
    said = {"action": "answer", "text": reply}
    return {
        "id": f"r-{number}",
        "text": f"what does plan {number} cost",
        "retrieved": DOCUMENTS,
        "prompt_tokens": 700 + number,
        "first_token_s": 2.0 + number / 100,
        "total_s": 4.0 + number / 100,
        "action": "answer",
        "reply": reply,
        "raw": json.dumps(said),
        # A stale verdict: the count scores the replies again and does not use it.
        "correct": False,
    } | changes


QUESTIONS = [
    *(question(n) for n in range(1, 9)),
    # A list answer is not scored by rule.
    question(9, answer=["a", "b"], answer_text="a, b"),
    question(10),
]
RUN_A = [
    row(1, "It is £16.01."),
    row(2, "It is £16.02."),
    # The same request, and the reply differs: right in the first run only.
    row(3, "It is £16.03."),
    # The same request and action, another reply with the same verdict.
    row(4, "It is £16.04."),
    # Other documents shown, and right in the second run only.
    row(5, "It is £15."),
    # The wording asked differs.
    row(6, "It is £16.06."),
    # Only the token count differs: a document's text was changed.
    row(7, "It is £16.07."),
    # The same request, and the action differs.
    row(8, "It is £16.08."),
    row(9, "a and b"),
    # In the first run only.
    row(10, "It is £16.10."),
]
RUN_B = [
    row(1, "It is £16.01."),
    row(2, "It is £16.02."),
    row(3, "It is £99."),
    row(4, "That plan is £16.04 a month."),
    row(5, "It is £16.05.", retrieved=["plans/b.md", "plans/a.md"]),
    row(6, "It is £16.06.", text="how much is plan 6"),
    row(7, "It is £16.07.", prompt_tokens=999),
    row(8, "I will pass you on.", action="hand_off", raw='{"action": "hand_off"}'),
    row(9, "a and b"),
]


@pytest.fixture
def pair(tmp_path, monkeypatch):
    questions = tmp_path / "generation.jsonl"
    questions.write_text("".join(json.dumps(q) + "\n" for q in QUESTIONS))
    for name, rows in (("first", RUN_A), ("second", RUN_B)):
        folder = tmp_path / name
        folder.mkdir()
        if name == "second":
            # A second execution: no row takes the same time twice.
            rows = [r | {"first_token_s": r["first_token_s"] + 0.3} for r in rows]
        (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        record = {"commits": [name], "settings": SETTINGS, "models": {"subject": "sha256:aa"}}
        (folder / "run.json").write_text(json.dumps(record))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = script("repeat_agreement")
    monkeypatch.setattr(module, "commit", lambda: "abc")
    command = ["repeat_agreement.py", str(tmp_path / "first"), str(tmp_path / "second")]
    return module, [*command, "--questions", str(questions)], tmp_path


def stops(module, monkeypatch, command: list[str], message: str) -> None:
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit, match=message):
        module.main()


def test_two_runs_are_set_beside_each_other_by_whether_the_request_was_the_same(
    pair, monkeypatch, capsys
):
    module, command, tmp_path = pair
    out = tmp_path / "repeat.json"
    monkeypatch.setattr(sys, "argv", [*command, "--out", str(out)])
    module.main()
    result = json.loads(out.read_text())
    assert json.loads(capsys.readouterr().out) == result
    assert (result["questions_in_both"], result["in_a_only"], result["in_b_only"]) == (9, 1, 0)
    same, differs = result["request_looks_the_same"], result["request_differs"]
    # r-1, r-2, r-3, r-4, r-8 and r-9: wording, documents and token count all agree.
    assert same["questions"] == 6
    identical = same["reply_identical"]
    assert (identical["count"], identical["of"], identical["share"]) == (3, 6, 0.5)
    assert identical["interval"] == "Wilson" and identical["interval_95"] == [0.1876, 0.8124]
    assert (same["action_the_same"]["count"], same["action_the_same"]["of"]) == (5, 6)
    # r-9 has a list answer and is not scored. The verdicts are worked out here: every
    # saved one says wrong.
    assert same["scored_in_both"] == 5
    assert (same["verdict_unchanged"]["count"], same["verdict_unchanged"]["of"]) == (3, 5)
    assert (same["right_in_a_only"], same["right_in_b_only"]) == (["r-3", "r-8"], [])
    assert differs["questions"] == 3
    assert differs["because_of"] == {"wording": 1, "documents_shown": 1, "prompt_tokens_alone": 1}
    assert (differs["reply_identical"]["count"], differs["reply_identical"]["of"]) == (2, 3)
    assert (differs["right_in_a_only"], differs["right_in_b_only"]) == ([], ["r-5"])
    assert (differs["verdict_unchanged"]["count"], differs["scored_in_both"]) == (2, 3)
    assert result["runs"] == {"a": "first", "b": "second"}
    # What the records agree on, and what records this old do not hold: nothing is
    # filled in for them, and the note says so and claims no temperature.
    assert result["configuration"]["the_same_in_both"] == {
        "model": "subject",
        "prompt": "baseline",
        "retriever": "keyword",
        "num_ctx": 8192,
        "top_k": 5,
        "seed": 0,
        "model_digests": {"subject": "sha256:aa"},
    }
    assert result["configuration"]["not_recorded_by_either"] == [
        "thinking",
        "temperature",
        "max_reply_tokens",
        "system_prompt_sha256",
        "reply_schema_sha256",
    ]
    how = result["read_with"][0]
    assert "each one run with seed 0." in how and "at temperature" not in how
    assert "none of the 9 questions timed in both took the same time" in how
    assert result["two_executions"] == {"timed_in_both": 9, "the_same_to_the_digit": 0}
    assert "Neither record holds thinking, temperature, max_reply_tokens" in how
    assert result["scored_by"]["rule_at_commit"] == "abc"
    assert len(result["scored_by"]["questions_sha256"]) == 64
    assert len(result["read_with"]) == 4 and "numpy" in result["worked_out_with"]
    # The order the runs are given in turns the two lists round and nothing else.
    turned = [command[0], command[2], command[1], *command[3:]]
    monkeypatch.setattr(sys, "argv", turned)
    module.main()
    back = json.loads(capsys.readouterr().out)
    assert (back["in_a_only"], back["in_b_only"]) == (0, 1)
    assert back["request_looks_the_same"]["right_in_b_only"] == ["r-3", "r-8"]
    assert back["request_looks_the_same"]["reply_identical"] == identical
    stops(module, monkeypatch, [*command, "--out", str(out)], "is not written over")


def test_a_reply_is_compared_as_the_model_sent_it():
    module = script("repeat_agreement")
    # The raw text where there is one: two replies that read the same may not be the same.
    assert module.reply_of({"raw": '{"a": 1}', "reply": "one"}) == '{"a": 1}'
    assert module.reply_of({"raw": "", "reply": "one"}) == "one"
    assert module.reply_of({}) == ""
    a = {"r": row(1, "It is £16.01.") | {"correct": True}}
    b = {"r": row(1, "It is £16.01.", raw='{"action":"answer","text":"It is £16.01."}')}
    b["r"]["correct"] = True
    found = module.agreement(a, b)["request_looks_the_same"]
    assert (found["reply_identical"]["count"], found["verdict_unchanged"]["count"]) == (0, 1)
    # Nothing in common is a count of none, not a failure.
    none = module.agreement(a, {})
    assert (none["questions_in_both"], none["in_a_only"]) == (0, 1)
    assert none["request_looks_the_same"]["reply_identical"] == {"count": 0, "of": 0}


LATER = {"thinking": False, "temperature": 0.0, "max_reply_tokens": 300}
LATER |= {"system_prompt_sha256": "aa", "reply_schema_sha256": "bb"}


def test_runs_of_two_configurations_are_not_counted_as_a_repeat(pair, monkeypatch, capsys):
    module, command, tmp_path = pair
    stops(module, monkeypatch, [command[0], command[1], command[1]], "given twice")
    files = {name: tmp_path / name / "run.json" for name in ("first", "second")}
    kept = files["second"].read_text()
    record = json.loads(kept)

    def recorded(name: str, settings: dict, **changes) -> None:
        files[name].write_text(json.dumps(record | {"settings": settings} | changes))

    # Each setting every record holds, alone.
    for setting, value in (
        ("model", "other"),
        ("prompt", "strict-hand-off"),
        ("retriever", "dense"),
        ("num_ctx", 4096),
        ("top_k", 10),
        ("seed", 1),
    ):
        recorded("second", SETTINGS | {setting: value})
        stops(module, monkeypatch, command, f"The runs differ in {setting}, so")
    recorded("second", SETTINGS, models={"subject": "sha256:bb"})
    stops(module, monkeypatch, command, "The runs differ in model_digests")
    # A record without one of them, or without the model's digest, says too little.
    recorded("second", {k: v for k, v in SETTINGS.items() if k != "seed"})
    stops(module, monkeypatch, command, "The record of second does not hold seed")
    recorded("second", SETTINGS, models={})
    stops(module, monkeypatch, command, "The record of second does not hold the model digests")
    # A reranker or search by section in one run only, or two rerankers, or two depths.
    reranked = {"reranker": "small", "rerank_depth": 50}
    for used, differs in (
        (reranked, "rerank_depth, reranker"),
        ({"by_section": True}, "by_section"),
    ):
        recorded("second", SETTINGS | used)
        stops(module, monkeypatch, command, f"The runs differ in {differs}, so")
    recorded("first", SETTINGS | reranked)
    for used, differs in (
        (reranked | {"reranker": "large"}, "reranker"),
        (reranked | {"rerank_depth": 20}, "rerank_depth"),
        # Two folders of one name with other weights, or another length of input.
        (reranked | {"reranker_source": "revision 2"}, "reranker_source"),
        (reranked | {"reranker_tokens": 256}, "reranker_tokens"),
    ):
        recorded("second", SETTINGS | used)
        stops(module, monkeypatch, command, f"The runs differ in {differs}, so")
    # Each later setting: differing where both records hold it.
    recorded("first", SETTINGS | LATER)
    for setting, value in (
        ("thinking", True),
        ("temperature", 0.8),
        ("max_reply_tokens", 2348),
        ("system_prompt_sha256", "cc"),
        ("reply_schema_sha256", "cc"),
    ):
        recorded("second", SETTINGS | LATER | {setting: value})
        stops(module, monkeypatch, command, f"The runs differ in {setting}, so")
    # In one record only: the older run cannot be shown to be of the same configuration.
    recorded("second", SETTINGS)
    stops(module, monkeypatch, command, "Only one of the two records holds max_reply_tokens")
    recorded("second", SETTINGS | LATER | {"thinking": True})
    recorded("first", SETTINGS)
    stops(module, monkeypatch, command, "Only one of the two records holds")
    # Both hold them and agree: the note gives the temperature the records give. What
    # says which questions were asked, and the commit, are no bar.
    recorded("first", SETTINGS | LATER | {"by_section": False})
    recorded("second", SETTINGS | LATER | {"subset": "nightly", "limit": 9}, commits=["later"])
    monkeypatch.setattr(sys, "argv", command)
    module.main()
    result = json.loads(capsys.readouterr().out)
    assert result["configuration"]["the_same_in_both"]["temperature"] == 0.0
    assert result["configuration"]["the_same_in_both"]["thinking"] is False
    assert "by_section" not in result["configuration"]["the_same_in_both"]
    assert result["configuration"]["not_recorded_by_either"] == []
    assert "each one run with seed 0 at temperature 0.0." in result["read_with"][0]
    assert "Neither record holds" not in result["read_with"][0]
    files["first"].write_text(kept.replace('"second"', '"first"'))
    files["second"].unlink()
    stops(module, monkeypatch, command, "second has no run.json")
    files["second"].write_text(kept)
    # A figure is kept only from a commit, and is printed from any checkout.
    for at in ("abc-changed", None):
        monkeypatch.setattr(module, "commit", lambda at=at: at)
        monkeypatch.setattr(sys, "argv", command)
        module.main()
        assert json.loads(capsys.readouterr().out)["scored_by"]["rule_at_commit"] == at
        late = [*command, "--out", str(tmp_path / "late.json")]
        stops(module, monkeypatch, late, "not at a commit with nothing changed")
    assert not (tmp_path / "late.json").exists()
    # A run with a question the file lacks cannot be scored by it.
    results = tmp_path / "second" / "results.jsonl"
    rows = results.read_text()
    results.write_text(rows + json.dumps(row(77, "x")) + "\n")
    monkeypatch.setattr(module, "commit", lambda: "abc")
    stops(module, monkeypatch, command, "are not in")
    results.write_text(rows)


def test_a_copy_of_a_run_is_not_a_second_run(pair, monkeypatch, capsys):
    module, command, tmp_path = pair
    copy = tmp_path / "copy"
    copy.mkdir()
    for name in ("results.jsonl", "run.json"):
        (copy / name).write_text((tmp_path / "first" / name).read_text())
    against_copy = [command[0], command[1], str(copy), *command[3:]]
    stops(module, monkeypatch, against_copy, "10 of the 10 questions timed in both folders")
    rows = [json.loads(line) for line in (copy / "results.jsonl").read_text().splitlines()]

    def saved(changed: list[dict]) -> None:
        (copy / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in changed))

    # A copy that was resumed: one row of the first execution left is enough to stop it,
    # whatever its total time says.
    again = [r | {"first_token_s": r["first_token_s"] + 0.25} for r in rows]
    saved([rows[0] | {"total_s": 9.0}, *again[1:]])
    stops(module, monkeypatch, against_copy, "1 of the 10 questions timed in both folders")
    # Every row timed anew: another execution, which here gave every reply again.
    saved(again)
    monkeypatch.setattr(sys, "argv", against_copy)
    module.main()
    result = json.loads(capsys.readouterr().out)
    same = result["request_looks_the_same"]
    assert same["reply_identical"]["count"] == same["questions"] == 10
    assert result["two_executions"] == {"timed_in_both": 10, "the_same_to_the_digit": 0}
    # Rows that hold no timings cannot say, and the note says so and does not claim it.
    saved([{k: v for k, v in r.items() if k != "first_token_s"} for r in rows])
    module.main()
    result = json.loads(capsys.readouterr().out)
    assert result["two_executions"] == {"timed_in_both": 0, "the_same_to_the_digit": 0}
    assert "Their rows hold no timings, so it is not checked" in result["read_with"][0]
    assert "They are two executions" not in result["read_with"][0]
    assert module.timed_the_same({}, {}) == {"timed_in_both": 0, "the_same_to_the_digit": 0}
