"""The baseline's parts: keyword search, the scoring rules, and one question end to end."""

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from chihozhwagroup import baseline, kb
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.questions import DocumentIndex
from chihozhwagroup.retrieval import DenseIndex, Embedder, HybridIndex, KeywordIndex
from chihozhwagroup.scoring import amounts_in_pence, matches, score

FACTS = Path(__file__).parent.parent / "facts"


@pytest.fixture(scope="module")
def kb_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("kb")
    kb.build(FACTS, out)
    return out


@pytest.fixture(scope="module")
def index(kb_dir) -> KeywordIndex:
    return KeywordIndex(kb_dir)


def says(text: str, seen: list[dict] | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        chunks = [
            {"message": {"role": "assistant", "content": text}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 900, "eval_count": 20},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return httpx.MockTransport(handler)


def question(**changes) -> dict:
    base = {
        "id": "q-1",
        "text": "How much is Mobile Core a month?",
        "type": "lookup",
        "split": "development",
        "expected": "answer",
        "answer": 1600,
        "answer_text": "£16",
        "needs": [],
    }
    return base | changes


def test_the_index_reads_every_document_and_never_the_manifest(kb_dir, index):
    files = [p for p in (kb_dir / "docs").rglob("*") if p.is_file()]
    assert len(index.paths) == len(files)
    assert all(path.startswith("docs/") for path in index.paths)
    assert all(text for text in index.texts)


def test_search_finds_a_document_about_the_thing_asked(index):
    hits = index.search("How much is Mobile Unlimited a month?", 5)
    assert len(hits) == 5
    assert hits[0].score >= hits[-1].score
    assert any("Mobile Unlimited" in hit.text for hit in hits)


def test_money_is_read_in_the_forms_people_write_it():
    assert amounts_in_pence("It is £16.00 a month") == {1600}
    assert amounts_in_pence("that's 16 pounds, or £1.5 a day") == {1600, 150}
    assert amounts_in_pence("40p a text") == {40}
    assert amounts_in_pence("1 pound 50 pence a minute") >= {150}
    assert amounts_in_pence("It is free.") == {0}


@pytest.mark.parametrize(
    ("changes", "reply", "expected"),
    [
        ({}, "Mobile Core is £16 a month.", True),
        ({}, "Mobile Core is £18 a month.", False),
        ({"answer": True, "answer_text": "yes"}, "Yes, it is included.", True),
        ({"answer": True, "answer_text": "yes"}, "No, it is not.", False),
        ({"answer": False, "answer_text": "no"}, "It isn't available there.", True),
        ({"answer": 30, "answer_text": "30 days"}, "You have thirty days.", False),
        ({"answer": 30, "answer_text": "30 days"}, "You have 30 days to do it.", True),
        ({"answer": 3, "answer_text": "3"}, "Up to three times.", True),
        ({"answer": ["a", "b"], "answer_text": "a; then b"}, "First a, then b.", None),
        ({"answer": 24, "answer_text": "24 months"}, "It has a 24-month warranty.", True),
        ({"answer": "customer", "answer_text": "the customer"}, "You set it in the app.", True),
        (
            {"answer": "customer", "answer_text": "the customer"},
            "It is set automatically by the system.",
            False,
        ),
        (
            {"type": "compare", "answer": "same", "answer_text": "they are the same"},
            "Both Cardiff and London have 99% 4G coverage.",
            True,
        ),
        (
            {"type": "compare", "answer": "same", "answer_text": "they are the same"},
            "Plymouth has better reception, though both are similar.",
            False,
        ),
        (
            {"type": "compare", "answer": "bath", "answer_text": "Bath"},
            "Bath has the better coverage.",
            True,
        ),
        (
            {"type": "compare", "answer": "same", "answer_text": "they are the same"},
            "Both cost the same.",
            True,
        ),
    ],
)
def test_an_answer_matches_only_when_it_holds_the_value(changes, reply, expected):
    assert matches(question(**changes), reply) is expected


def test_the_action_is_scored_before_the_answer():
    assert score(question(), "decline", "I do not have that.")["correct"] is False
    assert score(question(expected="decline", answer=None), "decline", "")["correct"] is True
    assert score(question(expected="decline", answer=None), "answer", "£5")["correct"] is False
    handed = score(
        question(expected="hand_off", answer="billing team"),
        "hand_off",
        "I am passing you to our billing team.",
    )
    assert handed["correct"] is True
    assert handed["names_the_team"] is True


def test_one_question_end_to_end_keeps_the_trace(kb_dir, index):
    seen: list[dict] = []
    reply = json.dumps({"action": "answer", "reply": "It is £16 a month."})
    client = OllamaClient("subject", num_ctx=8192, transport=says(reply, seen))
    row = baseline.answer(client, index, question())
    assert row["correct"] is True
    assert row["failure"] is None
    assert len(row["retrieved"]) == baseline.TOP_K
    assert row["prompt_tokens"] == 900
    sent = seen[0]["messages"]
    # The fixed instruction is first and the question is last, for the prefix cache.
    assert sent[0]["content"] == baseline.SYSTEM
    assert sent[1]["content"].endswith("Customer's message: How much is Mobile Core a month?")
    assert "tools" not in seen[0]


def test_a_reply_that_is_not_the_asked_for_json_is_a_failure_not_a_crash(index):
    client = OllamaClient("subject", num_ctx=8192, transport=says("Sure! It is £16."))
    row = baseline.answer(client, index, question())
    assert row["failure"] == "unreadable_reply"
    assert row["correct"] is False


def test_retrieval_is_scored_against_the_manifest_by_path(kb_dir, index):
    records = [
        json.loads(line) | {}
        for line in (kb_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    relevance = DocumentIndex([r | {"doc_id": r["path"]} for r in records])
    stated = next(s for r in records for s in r["states"] if r["status"] == "current")
    need = {"atom": stated["atom"], "value": stated["value"], "item": None, "announced": False}
    holder = next(r["path"] for r in records if stated in r["states"] and stated["part"] is None)
    asked = question(needs=[need])
    assert baseline.retrieval_measures(asked, [holder], relevance)["all_needs_retrieved"] is True
    assert baseline.retrieval_measures(asked, [], relevance)["all_needs_retrieved"] is False


def test_the_summary_separates_retrieval_from_answering():
    def row(correct, retrieved, expected="answer"):
        return {
            "type": "lookup",
            "wording": "template",
            "expected": expected,
            "correct": correct,
            "right_action": True,
            "failure": None,
            "all_needs_retrieved": retrieved,
        }

    result = baseline.summarise(
        [row(True, True), row(False, True), row(False, False), row(None, True)]
    )["all"]
    assert result["questions"] == 4
    assert result["correct"] == round(1 / 3, 4)
    assert result["not_scored_by_rule"] == 1
    assert result["all_needs_retrieved"] == 0.75
    assert result["correct_when_all_needs_retrieved"] == 0.5
    assert result["correct_when_not"] == 0.0


def test_the_strict_prompt_differs_from_the_baseline_in_the_hand_off_rule_only(index):
    strict = baseline.PROMPTS["strict-hand-off"]
    assert baseline.PROMPTS["baseline"] == baseline.SYSTEM
    assert strict.replace(baseline.STRICT_HAND_OFF_RULE, baseline.HAND_OFF_RULE) == baseline.SYSTEM
    seen: list[dict] = []
    reply = json.dumps({"action": "answer", "reply": "It is £16 a month."})
    client = OllamaClient("subject", num_ctx=8192, transport=says(reply, seen))
    baseline.answer(client, index, question(), strict)
    assert seen[0]["messages"][0]["content"] == strict


def test_two_runs_are_compared_on_their_discordant_pairs():
    import importlib.util

    path = Path(__file__).parent.parent / "scripts" / "compare_runs.py"
    spec = importlib.util.spec_from_file_location("compare_runs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def run(correct: list) -> dict:
        return {
            str(i): {"correct": c, "expected": "answer", "action": "answer"}
            for i, c in enumerate(correct)
        }

    # The last two questions are each unscored in one run, and are left out of both sides.
    a = run([True] * 10 + [False] * 10 + [None, True])
    b = run([True] * 8 + [False] * 2 + [True] * 9 + [False] + [True, None])
    result = module.compare(a, b, draws=2000)
    assert result["questions"] == 20
    assert result["discordant_share"] == 0.55
    assert result["groups_resampled"] == 20
    # Questions that share a key are resampled together.
    keys = {str(i): f"key-{i // 2}" for i in range(22)}
    grouped = module.compare(a, b, keys, draws=2000)
    assert grouped["groups_resampled"] == 10
    assert grouped["difference_b_minus_a"] == 0.35
    assert (result["right_in_a_only"], result["right_in_b_only"]) == (2, 9)
    assert result["difference_b_minus_a"] == 0.35
    assert result["difference_95_interval"][0] < 0.35 < result["difference_95_interval"][1]
    assert module.mcnemar_exact(2, 9) == pytest.approx(0.0654, abs=1e-4)
    assert module.mcnemar_exact(0, 0) == 1.0
    assert module.mcnemar_exact(5, 5) == 1.0


def embeds_by_words(seen: list[dict]) -> httpx.MockTransport:
    """A stand-in embedding model: one dimension per word of a small vocabulary."""
    vocabulary = ["unlimited", "roaming", "fibre", "refund", "warranty", "voicemail"]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        rows = [[text.lower().count(word) + 0.01 for word in vocabulary] for text in body["input"]]
        return httpx.Response(200, json={"embeddings": rows})

    return httpx.MockTransport(handler)


def test_dense_search_is_exact_cosine_and_its_cache_is_reused(index, tmp_path):
    seen: list[dict] = []
    embedder = Embedder(transport=embeds_by_words(seen))
    dense = DenseIndex(index, embedder, tmp_path)
    assert dense.matrix.shape == (len(index.paths), 6)
    assert np.allclose(np.linalg.norm(dense.matrix, axis=1), 1.0, atol=1e-5)
    assert seen[0]["truncate"] is False
    assert seen[0]["input"][0].startswith("search_document: ")
    calls = len(seen)
    hits = dense.search("voicemail", 5)
    assert seen[-1]["input"] == ["search_query: voicemail"]
    assert all("voicemail" in hit.text.lower() for hit in hits)
    assert hits[0].score >= hits[-1].score
    again = DenseIndex(index, embedder, tmp_path)
    assert len(seen) == calls + 1
    assert np.array_equal(again.matrix, dense.matrix)


def test_fusion_ranks_a_document_found_by_both_above_one_found_by_either(index, tmp_path):
    dense = DenseIndex(index, Embedder(transport=embeds_by_words([])), tmp_path)
    hybrid = HybridIndex(index, dense, depth=20)
    query = "How long are voicemail messages kept?"
    by_keyword = [hit.path for hit in index.search(query, 20)]
    by_dense = [hit.path for hit in dense.search(query, 20)]
    fused = hybrid.search(query, 5)
    assert len(fused) == 5
    in_both = set(by_keyword) & set(by_dense)
    assert in_both
    assert fused[0].path in in_both
    assert fused[0].score <= 2 / 61
