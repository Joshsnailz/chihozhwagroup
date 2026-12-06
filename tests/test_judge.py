"""The judge's second pass, against a stand-in for the judge model."""

import json

import httpx
import pytest

from chihozhwagroup import judge
from chihozhwagroup.ollama import OllamaClient


def says(texts: list[str], seen: list[dict] | None = None) -> httpx.MockTransport:
    waiting = list(texts)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        chunks = [
            {"message": {"role": "assistant", "content": waiting.pop(0)}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 500, "eval_count": 20},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return httpx.MockTransport(handler)


def verdict(value: str) -> str:
    return json.dumps({"reasoning": "Because.", "verdict": value})


ROW = {
    "id": "q-1",
    "text": "how much is mobile core",
    "action": "answer",
    "reply": "Mobile Core is £16 a month.",
    "expected": "answer",
    "correct": True,
    "retrieved": ["docs/a.txt"],
}
QUESTION = {"id": "q-1", "expected": "answer", "answer_text": "£16"}


def test_an_answer_gets_two_separate_judgements():
    seen: list[dict] = []
    client = OllamaClient(
        "judge", num_ctx=8192, transport=says([verdict("correct"), verdict("not_grounded")], seen)
    )
    judged = judge.judge_row(client, ROW, QUESTION, ["Mobile Core costs £16 a month."])
    assert judged["correct"] is True
    assert judged["grounded"] is False
    assert judged["correct_seconds"] >= 0 and judged["grounded_seconds"] >= 0
    assert "Answer in the key: £16" in seen[0]["messages"][1]["content"]
    # The groundedness judge sees the documents, the question and the reply, never the key.
    assert "Mobile Core costs £16 a month." in seen[1]["messages"][1]["content"]
    assert f"Customer's message: {ROW['text']}" in seen[1]["messages"][1]["content"]
    assert "key" not in seen[1]["messages"][1]["content"].lower()
    assert list(seen[0]["format"]["properties"]) == ["reasoning", "verdict"]


def test_hand_offs_and_declines_are_not_judged():
    client = OllamaClient("judge", num_ctx=8192, transport=says([]))
    judged = judge.judge_row(client, ROW | {"action": "decline"}, QUESTION, ["x"])
    assert judged == {"id": "q-1", "correct": None, "grounded": None}


def test_an_answer_to_a_question_that_should_be_declined_is_judged_for_grounding_only():
    client = OllamaClient("judge", num_ctx=8192, transport=says([verdict("not_grounded")]))
    judged = judge.judge_row(client, ROW, QUESTION | {"expected": "decline"}, ["x"])
    assert judged["correct"] is None
    assert judged["grounded"] is False


def test_an_unreadable_judgement_is_no_verdict():
    client = OllamaClient("judge", num_ctx=8192, transport=says(["nonsense", verdict("grounded")]))
    judged = judge.judge_row(client, ROW, QUESTION, ["x"])
    assert judged["correct"] is None
    assert judged["grounded"] is True


def test_kappa_is_one_for_full_agreement_zero_for_chance_and_matches_a_worked_example():
    assert judge.agreement([(True, True), (False, False)])["kappa"] == 1.0
    chance = [(True, True), (True, False), (False, True), (False, False)]
    assert judge.agreement(chance)["kappa"] == 0.0
    # 20 both yes, 5 first only, 10 second only, 15 both no: observed 0.7, chance 0.5.
    worked = [(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10
    worked += [(False, False)] * 15
    result = judge.agreement(worked)
    assert result["agreement"] == 0.7
    assert result["kappa"] == pytest.approx(0.4)
    assert (result["first_only"], result["second_only"]) == (5, 10)
    assert judge.agreement([])["kappa"] is None
    assert judge.agreement([(True, True)])["kappa"] is None


def test_the_summary_compares_the_judge_with_the_rule_and_with_people():
    rows = [ROW | {"id": str(i), "correct": i < 3} for i in range(4)]
    judged = [{"id": str(i), "correct": i < 2, "grounded": i != 1} for i in range(4)]
    labels = [{"id": "0", "correct": True, "grounded": True}, {"id": "1", "correct": False}]
    result = judge.summarise(rows, judged, labels)
    assert result["judged_correct"] == 0.5
    assert result["judged_grounded"] == 0.75
    assert (result["rows"], result["answers_judged_for_correctness"]) == (4, 4)
    declined = [*judged[:3], {"id": "3", "correct": None, "grounded": None}]
    fewer = judge.summarise(rows, declined, [])
    assert (fewer["rows"], fewer["answers_judged_for_correctness"]) == (4, 3)
    assert fewer["answers_judged_for_grounding"] == 3 and "judged" not in fewer
    # A correctness verdict that could not be read is no verdict, though grounding was.
    unread = [*judged[:3], {"id": "3", "correct": None, "grounded": True}]
    assert judge.summarise(rows, unread, [])["no_verdict"] == 1
    assert judge.summarise(rows, judged, [])["no_verdict"] == 0
    assert result["correct_and_grounded"] == 0.25
    assert result["judge_against_rule_on_correct"]["agreement"] == 0.75
    assert result["judge_against_human_on_correct"]["items"] == 2
    assert result["judge_against_human_on_correct"]["agreement"] == 0.5
    assert result["judge_against_human_on_grounded"]["items"] == 1
    assert result["hand_labelled_items"] == {"correct": 2, "grounded": 1}
    assert judge.summarise(rows, judged, [])["hand_labelled_items"] == {
        "correct": 0,
        "grounded": 0,
    }


def test_the_prompts_hash_changes_with_any_prompt(monkeypatch):
    before = judge.prompts_hash()
    monkeypatch.setattr(judge, "GROUNDED_USER", judge.GROUNDED_USER + " ")
    assert judge.prompts_hash() != before


def test_the_judge_reads_the_section_a_run_by_section_showed(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "terms.md").write_text("# Terms\n\n## 1. One\n\nfirst\n\n## 2. Two\n\nsecond\n")
    (docs / "a.txt").write_text("whole")
    texts: dict = {}
    row = {"retrieved": ["docs/terms.md", "docs/a.txt", "docs/terms.md"]}
    whole = judge.shown_documents(tmp_path, row, texts)
    assert whole[0] == whole[2] and "first" in whole[0] and "second" in whole[0]
    assert whole[1] == "whole"
    cut = judge.shown_documents(tmp_path, row | {"retrieved_sections": [2, 0, 1]}, texts)
    assert cut[0] == "# Terms\n\n## 2. Two\n\nsecond" and cut[1] == "whole"
    assert cut[2] == "# Terms\n\n## 1. One\n\nfirst"
