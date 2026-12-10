"""Reranking and search by section. The first search and the cross-encoder are stood in for."""

import argparse
import hashlib
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from chihozhwagroup import baseline, retrieval
from chihozhwagroup import config as retrieval_config
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.questions import DocumentIndex
from chihozhwagroup.retrieval import (
    DenseIndex,
    Hit,
    HybridIndex,
    KeywordIndex,
    RerankedIndex,
    Reranker,
    sections,
)

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "roaming", "bill", "spain", "price", "the", "a"]


class Session:
    """Stands in for the model: a pair scores the number of its tokens that the question
    and the document share, read from the ids and the mask it is given."""

    def __init__(self, inputs: tuple[str, ...] = ("input_ids", "attention_mask")) -> None:
        self.inputs, self.given = inputs, []

    def get_inputs(self) -> list:
        return [type("Input", (), {"name": name})() for name in self.inputs]

    def run(self, _, given: dict) -> list:
        self.given.append(given)
        logits = []
        for ids, mask in zip(given["input_ids"], given["attention_mask"], strict=True):
            kept = [int(i) for i, m in zip(ids, mask, strict=True) if m]
            end = kept.index(3)
            logits.append([float(len(set(kept[1:end]) & set(kept[end + 1 : -1])))])
        return [np.asarray(logits, dtype=np.float32)]


SOURCE = "repository: someone/tiny-reranker\nrevision: abc123\n"


def reranker_folder(out: Path, words: list[str]) -> Path:
    """A folder as `Reranker` loads it, with a tokenizer of whole words from `words`."""
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", words.index("[CLS]")), ("[SEP]", words.index("[SEP]"))],
    )
    out.mkdir()
    tokenizer.save(str(out / "tokenizer.json"))
    (out / "model.onnx").write_bytes(b"stand-in")
    (out / "SOURCE").write_text(SOURCE)
    return out


@pytest.fixture
def folder(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(retrieval.onnxruntime, "InferenceSession", lambda *a, **k: Session())
    return reranker_folder(tmp_path / "tiny-reranker", WORDS)


def test_a_reranker_scores_each_pair_and_pads_the_short_ones(folder):
    reranker = Reranker(folder, batch=2)
    texts = ["the bill", "roaming price spain", "a price", "spain the roaming a bill"]
    assert reranker.scores("roaming spain", texts) == [0.0, 2.0, 0.0, 2.0]
    assert reranker.name == "tiny-reranker"
    # Two batches of two, each padded to its longer pair and masked where padded.
    first, second = reranker.session.given
    assert first["input_ids"].tolist() == [[2, 4, 6, 3, 8, 5, 3, 0], [2, 4, 6, 3, 4, 7, 6, 3]]
    assert first["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1, 1, 0], [1] * 8]
    assert second["input_ids"].shape == (2, 10) and first["input_ids"].dtype == np.int64
    # This model takes no token types, so none are sent.
    assert set(first) == {"input_ids", "attention_mask"}
    assert (reranker.pairs, reranker.cut) == (4, 0)


def test_a_reranker_is_given_what_its_model_asks_for(folder, monkeypatch):
    asked = ("input_ids", "attention_mask", "token_type_ids")
    monkeypatch.setattr(retrieval.onnxruntime, "InferenceSession", lambda *a, **k: Session(asked))
    reranker = Reranker(folder)
    reranker.scores("roaming", ["the bill", "price"])
    # The document's tokens are marked as the second text, and the padding as neither.
    assert reranker.session.given[0]["token_type_ids"].tolist() == [
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1, 0],
    ]


def test_a_pair_too_long_for_the_model_is_cut_at_the_documents_end_and_counted(folder, monkeypatch):
    monkeypatch.setattr(retrieval, "RERANKER_TOKENS", 8)
    reranker = Reranker(folder)
    scores = reranker.scores("roaming spain", ["the a the a bill price roaming", "bill"])
    sent = reranker.session.given[0]["input_ids"].tolist()
    # The question is whole and the document lost its end: "roaming" was past the cut.
    assert sent[0] == [2, 4, 6, 3, 8, 9, 8, 3]
    assert scores == [0.0, 0.0]
    assert (reranker.pairs, reranker.cut) == (2, 1)


def test_a_reranker_folder_without_its_files_stops(tmp_path):
    with pytest.raises(SystemExit, match=r"model\.onnx is not there, so .* is not a reranker"):
        Reranker(tmp_path)


def test_short_pairs_are_padded_with_the_tokenizers_own_padding_token(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval.onnxruntime, "InferenceSession", lambda *a, **k: Session())
    # A tokenizer that pads with <pad>, and not at 0.
    other = ["[UNK]", "<pad>", "[CLS]", "[SEP]", "roaming", "bill", "spain", "price", "the", "a"]
    reranker = Reranker(reranker_folder(tmp_path / "other", other))
    assert reranker.pad == 1
    assert reranker.scores("roaming", ["the bill", "price"]) == [0.0, 0.0]
    assert reranker.session.given[0]["input_ids"].tolist() == [
        [2, 4, 3, 8, 5, 3],
        [2, 4, 3, 7, 3, 1],
    ]
    # One that has both pads with [PAD].
    both = ["<pad>", "[UNK]", "[CLS]", "[SEP]", "roaming", "bill", "spain", "[PAD]", "the", "a"]
    assert Reranker(reranker_folder(tmp_path / "both", both)).pad == 7
    # One that has neither cannot be padded, and says so.
    neither = ["[UNK]", "[CLS]", "[SEP]", "roaming"]
    with pytest.raises(SystemExit, match=r"has no \[PAD\] or <pad> token"):
        Reranker(reranker_folder(tmp_path / "neither", neither))


def test_the_document_is_cut_and_never_the_question_even_when_the_question_is_longer(
    folder, monkeypatch
):
    monkeypatch.setattr(retrieval, "RERANKER_TOKENS", 8)
    reranker = Reranker(folder)
    # Four tokens of question, three of document, and room for eight with the three marks.
    reranker.scores("roaming spain price bill", ["the a the"])
    assert reranker.session.given[0]["input_ids"].tolist() == [[2, 4, 6, 7, 5, 3, 8, 3]]
    assert (reranker.cut, reranker.questions_cut) == (1, 0)


def test_a_question_longer_than_half_the_room_is_cut_to_half_and_counted(folder, monkeypatch):
    monkeypatch.setattr(retrieval, "RERANKER_TOKENS", 8)
    reranker = Reranker(folder)
    assert reranker.fitted("roaming spain price bill") == "roaming spain price bill"
    # One token over half is cut to half, not left a token long.
    assert reranker.fitted("roaming spain price bill the").split() == [
        "roaming", "spain", "price", "bill",
    ]  # fmt: skip
    assert reranker.fitted("roaming spain price bill the a").split() == [
        "roaming", "spain", "price", "bill",
    ]  # fmt: skip
    # Without the cut the tokenizer cannot fit such a pair at all.
    assert reranker.scores("roaming spain price bill the a", ["bill", "spain a"]) == [1.0, 1.0]
    sent = reranker.session.given[0]["input_ids"].tolist()
    assert sent == [[2, 4, 6, 7, 5, 3, 5, 3], [2, 4, 6, 7, 5, 3, 6, 3]]
    # Two calls to fitted and one to scores with a long question.
    assert reranker.questions_cut == 3 and reranker.cut == 1


def test_the_real_reranker_puts_the_matching_document_first():
    """The weights themselves, where they have been fetched. Everything above stands in for them."""
    try:
        real = retrieval_config.data_path("data/models/ms-marco-MiniLM-L6-v2")
    except SystemExit:
        pytest.skip("the data drive is not mounted")
    if not (real / "model.onnx").exists():
        pytest.skip("the reranker has not been fetched")
    reranker = Reranker(real)
    texts = [
        "Roaming in Spain is free on every plan.",
        "The bill is sent on the first of the month.",
        "Full fibre is available in Derby.",
    ]
    scores = reranker.scores("When do I get my bill?", texts)
    assert max(range(3), key=scores.__getitem__) == 1
    # The same pairs one at a time give the same scores: padding does not move them.
    alone = [Reranker(real, batch=1).scores("When do I get my bill?", [text])[0] for text in texts]
    assert scores == pytest.approx(alone, abs=1e-4)


class First:
    """A first search that returns what it is told to, and records how deep it was asked."""

    def __init__(self, hits: list[Hit]) -> None:
        self.hits, self.asked = hits, []

    def search(self, query: str, k: int = 5) -> list[Hit]:
        self.asked.append(k)
        return self.hits[:k]


class Scores:
    def __init__(self, by_text: dict[str, float]) -> None:
        self.by_text = by_text

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [self.by_text[text] for text in texts]


def test_reranking_reorders_the_first_searchs_best_and_nothing_beyond_them():
    hits = [Hit(f"docs/{name}.md", name, 9.0 - i) for i, name in enumerate("abcdef")]
    first = First(hits)
    scores = Scores({"a": 0.1, "b": 0.9, "c": 0.9, "d": 0.5, "e": 7.0, "f": 8.0})
    index = RerankedIndex(first, scores, depth=4)  # type: ignore[arg-type]
    found = index.search("anything", 3)
    # e and f score highest and are never seen: the first search put them fifth and sixth.
    # b and c tie, and go by path.
    assert [hit.path for hit in found] == ["docs/b.md", "docs/c.md", "docs/d.md"]
    # By path whatever order the first search had them in.
    turned = RerankedIndex(First([hits[2], hits[1], hits[3], hits[0]]), scores, depth=4)  # type: ignore[arg-type]
    assert [hit.path for hit in turned.search("anything", 2)] == ["docs/b.md", "docs/c.md"]
    assert [hit.score for hit in found] == [0.9, 0.9, 0.5]
    assert first.asked == [4]
    # Asked for more than the depth, the first search is asked for that many.
    assert len(index.search("anything", 6)) == 6 and first.asked == [4, 6]
    # A section stays with its hit.
    cut = [Hit("docs/t.md", "two", 2.0, 2), Hit("docs/t.md", "one", 1.0, 1)]
    again = RerankedIndex(First(cut), Scores({"one": 0.0, "two": 0.0}))  # type: ignore[arg-type]
    assert [(hit.section, hit.text) for hit in again.search("x", 2)] == [(1, "one"), (2, "two")]
    again = RerankedIndex(First(cut), Scores({"one": 0.0, "two": 1.0}))  # type: ignore[arg-type]
    assert [hit.section for hit in again.search("x", 2)] == [2, 1]


TERMS = """# Terms: mobile

These terms apply to mobile services.

## 1. Cooling-off period

A new plan can be cancelled within 14 days.

## 2. Early termination charge

Leaving early costs 80% of the remaining monthly price.
"""


def test_a_document_is_cut_at_its_section_headings_and_each_keeps_the_opening():
    first, second = sections(TERMS)
    assert first == (
        "# Terms: mobile\n\nThese terms apply to mobile services.\n\n"
        "## 1. Cooling-off period\n\nA new plan can be cancelled within 14 days."
    )
    assert second.startswith("# Terms: mobile\n\nThese terms apply to mobile services.\n\n## 2. ")
    assert "Cooling-off" not in second and second.endswith("monthly price.")
    # One heading, or none, or a deeper or shallower one, leaves the document whole.
    for whole in (
        "# Roaming\n\n## At a glance\n\nFree in the EU.",
        "Roaming is free in the EU.",
        "# A\n\n### One\n\ntext\n\n### Two\n\ntext",
        "# A\n\ntext\n\n# B\n\ntext",
        "Costs ## 1 and ## 2 are on one line.",
    ):
        assert sections(whole) == [whole]
    # A document that opens on a section has nothing above its sections.
    assert sections("## One\n\na\n\n## Two\n\nb") == ["## One\n\na", "## Two\n\nb"]


def test_search_by_section_finds_the_section_under_the_documents_path(tmp_path):
    docs = tmp_path / "docs" / "terms"
    docs.mkdir(parents=True)
    (docs / "mobile.md").write_text(TERMS)
    (docs / "roaming.md").write_text("# Roaming\n\nRoaming in Spain is free on every plan.")
    (tmp_path / "manifest.jsonl").write_text(json.dumps({"never": "read"}))
    whole = KeywordIndex(tmp_path)
    assert (len(whole.texts), whole.documents_cut) == (2, 0)
    assert [hit.section for hit in whole.search("early termination charge", 2)] == [0, 0]
    # Asked for more than there is, a search gives all there is.
    assert len(whole.search("early termination charge", 50)) == 2
    cut = KeywordIndex(tmp_path, by_section=True)
    assert (len(cut.texts), cut.documents_cut) == (3, 1)
    best = cut.search("early termination charge", 3)
    assert (best[0].path, best[0].section) == ("docs/terms/mobile.md", 2)
    assert best[0].text.startswith("# Terms: mobile") and "Cooling-off" not in best[0].text
    # The other section of the same document is a hit of its own, under the same path.
    assert {(hit.path, hit.section) for hit in best} == {
        ("docs/terms/mobile.md", 1),
        ("docs/terms/mobile.md", 2),
        ("docs/terms/roaming.md", 0),
    }


def test_sections_are_offered_with_keyword_search_only(tmp_path):
    with pytest.raises(SystemExit, match="keyword search only"):
        retrieval.make_retriever("hybrid", tmp_path, by_section=True)


# The runner with a reranker, and by section.


def small_kb(tmp_path: Path) -> Path:
    """Three documents, one of them with two sections, and a manifest of what each states."""
    docs = tmp_path / "kb" / "docs" / "terms"
    docs.mkdir(parents=True)
    (docs / "mobile.md").write_text(TERMS)
    (docs / "roaming.md").write_text("# Roaming\n\nRoaming in Spain is free on every plan.")
    (docs / "bill.md").write_text("# The bill\n\nThe bill is sent on the first of the month.")
    states = {
        "mobile": [("policy.cooling-off.days", 14), ("policy.early-termination.percent", 80)],
        "roaming": [("roaming.spain.price", 0)],
        "bill": [("policy.bill.day", 1)],
    }
    manifest = [
        {
            "path": f"docs/terms/{name}.md",
            "states": [{"atom": a, "value": v, "true_today": True, "part": None} for a, v in told],
        }
        for name, told in states.items()
    ]
    kb = tmp_path / "kb"
    (kb / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in manifest) + "\n")
    (kb / "manifest.json").write_text("{}")
    return kb


def need(atom: str, value: object) -> dict:
    return {"atom": atom, "value": value, "item": None, "announced": False}


def a_question(**changes) -> dict:
    asked = {
        "id": "q-1", "text": "What is the early termination charge?", "type": "lookup",
        "split": "development", "expected": "answer", "answer": 80, "answer_text": "80%",
        "needs": [need("policy.early-termination.percent", 80)], "subsets": [], "key": "k",
        "traps": [],
    }  # fmt: skip
    return asked | changes


def replies(seen: list[dict]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        said = json.dumps({"action": "answer", "reply": "It is 80%."})
        chunks = [
            {"message": {"role": "assistant", "content": said}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 500, "eval_count": 9},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return httpx.MockTransport(handler)


def run(tmp_path: Path, monkeypatch, name: str, questions: list[dict], **options) -> tuple:
    """One run of the runner on the small knowledge base: its record, rows, summary, requests."""
    kb = tmp_path / "kb" if (tmp_path / "kb").exists() else small_kb(tmp_path)
    file = tmp_path / "questions.jsonl"
    file.write_text("\n".join(json.dumps(q) for q in questions) + "\n")
    seen: list[dict] = []
    client = OllamaClient("subject", num_ctx=8192, transport=replies(seen))
    monkeypatch.setattr(baseline, "OllamaClient", lambda *a, **k: client)
    monkeypatch.setattr(baseline.provenance, "model_digests", lambda names, url: {"subject": "d"})
    monkeypatch.setattr(baseline.provenance, "environment", lambda url, models: {"python": "3"})
    monkeypatch.setattr(baseline.provenance, "commit", lambda: "abc")
    plain = {
        "subset": None, "wording": None, "split": None, "limit": 0, "model": "subject",
        "retriever": "keyword", "base_url": "http://localhost:1", "prompt": "baseline",
        "top_k": 2, "thinking": False, "rerank": None, "rerank_depth": None, "sections": False,
    }  # fmt: skip
    out = tmp_path / name
    args = argparse.Namespace(**(plain | {"questions": file, "kb": kb, "out": out} | options))
    summary = baseline.run(args)
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    return json.loads((out / "run.json").read_text()), rows, summary, seen


def test_a_plain_run_records_and_shows_nothing_of_the_two_changes(tmp_path, monkeypatch):
    record, rows, summary, seen = run(tmp_path, monkeypatch, "plain", [a_question()])
    for name in (
        "reranker", "rerank_depth", "reranker_source", "reranker_tokens", "by_section",
        "documents_cut_into_sections", "index_entries",
    ):  # fmt: skip
        assert name not in record["settings"] and name not in summary
    assert "reranker" not in record["inputs"]
    (row,) = rows
    assert "retrieved_sections" not in row and "pairs_cut_for_the_reranker" not in row
    assert "all_needs_retrieved_from_whole_documents" not in row
    assert row["search_s"] >= 0 and "median_search_s" in summary["all"]
    assert "p95_search_s" in summary["all"] and "p95_search_and_first_token_s" in summary["all"]
    assert "all_needs_retrieved_from_whole_documents" not in summary["all"]
    # As many documents as asked for, each named by its path alone.
    shown = seen[0]["messages"][1]["content"]
    assert len(row["retrieved"]) == 2 and shown.count("[Document ") == 2
    assert shown.startswith("[Document 1: docs/terms/mobile.md]\n# Terms: mobile")
    assert "Cooling-off" in shown and "section" not in shown.split("\n")[0]


def test_a_run_by_section_shows_the_section_and_bounds_what_it_is_credited_with(
    tmp_path, monkeypatch
):
    second = a_question(
        id="q-2", text="Is roaming in Spain free?", needs=[need("roaming.spain.price", 0)]
    )
    record, rows, summary, seen = run(
        tmp_path, monkeypatch, "cut", [a_question(), second], sections=True, top_k=1
    )
    assert record["settings"]["by_section"] is True and summary["by_section"] is True
    # One document of three is cut in two, so the index has four entries.
    for told in (record["settings"], summary):
        assert (told["documents_cut_into_sections"], told["index_entries"]) == (1, 4)
    first, other = rows
    assert (first["retrieved"], first["retrieved_sections"]) == (["docs/terms/mobile.md"], [2])
    shown = seen[0]["messages"][1]["content"]
    assert shown.startswith("[Document 1: docs/terms/mobile.md, section 2]\n# Terms: mobile")
    # The section is shown and the rest of its document is not.
    assert "Early termination" in shown and "Cooling-off" not in shown
    # The document states the fact, so the section is credited with it; counted by whole
    # documents alone, nothing here is sure to hold it.
    assert first["all_needs_retrieved"] is True
    assert first["all_needs_retrieved_from_whole_documents"] is False
    # A whole document counts in both, and its row has no sections to list.
    assert "retrieved_sections" not in other
    assert other["all_needs_retrieved"] is other["all_needs_retrieved_from_whole_documents"] is True
    every = summary["all"]
    assert (every["all_needs_retrieved"], every["all_needs_retrieved_from_whole_documents"]) == (
        1.0,
        0.5,
    )
    # Scored again, the run is still told as one by section.
    again = baseline.rescore(
        argparse.Namespace(questions=tmp_path / "questions.jsonl", out=tmp_path / "cut")
    )
    assert (again["by_section"], again["documents_cut_into_sections"], again["index_entries"]) == (
        True,
        1,
        4,
    )
    assert again["all"]["all_needs_retrieved_from_whole_documents"] == 0.5
    # A run is not resumed with the search changed under it.
    with pytest.raises(SystemExit, match=r"different: settings\.by_section"):
        run(tmp_path, monkeypatch, "cut", [a_question(), second], top_k=1)


def test_what_a_section_is_credited_with_is_bounded_by_the_whole_documents(tmp_path):
    kb = small_kb(tmp_path)
    manifest = [json.loads(line) for line in (kb / "manifest.jsonl").read_text().splitlines()]
    relevance = DocumentIndex([record | {"doc_id": record["path"]} for record in manifest])
    two = a_question(
        needs=[need("policy.early-termination.percent", 80), need("roaming.spain.price", 0)]
    )
    paths = ["docs/terms/mobile.md", "docs/terms/roaming.md"]
    assert "all_needs_retrieved_from_whole_documents" not in baseline.retrieval_measures(
        two, paths, relevance
    )
    both_whole = baseline.retrieval_measures(two, paths, relevance, [0, 0])
    assert both_whole["all_needs_retrieved_from_whole_documents"] is True
    one_cut = baseline.retrieval_measures(two, paths, relevance, [2, 0])
    assert one_cut["all_needs_retrieved"] is True
    assert one_cut["all_needs_retrieved_from_whole_documents"] is False
    other_cut = baseline.retrieval_measures(two, paths, relevance, [0, 3])
    assert other_cut["all_needs_retrieved_from_whole_documents"] is False


def test_a_reranked_run_shows_the_rerankers_best_and_records_the_reranker(
    folder, tmp_path, monkeypatch
):
    # The stand-in scores a document by the words it shares with the question, of the
    # few words it knows: "bill" is one, so the bill page comes first for this question
    # though keyword search puts it last.
    asks = a_question(
        text="early termination charge on the bill", needs=[need("policy.bill.day", 1)]
    )
    _, plain, _, _ = run(tmp_path, monkeypatch, "plain", [asks])
    assert "docs/terms/bill.md" not in plain[0]["retrieved"][:1]
    record, rows, summary, _ = run(
        tmp_path, monkeypatch, "reranked", [asks], rerank=folder, rerank_depth=3, top_k=1
    )
    (row,) = rows
    assert row["retrieved"] == ["docs/terms/bill.md"] and row["all_needs_retrieved"] is True
    assert row["pairs_cut_for_the_reranker"] == 0 and row["search_s"] >= 0
    assert (record["settings"]["reranker"], record["settings"]["rerank_depth"]) == (
        "tiny-reranker",
        3,
    )
    assert (summary["reranker"], summary["rerank_depth"]) == ("tiny-reranker", 3)
    assert record["inputs"]["reranker"] == baseline.provenance.file_hash(folder)
    # Where the reranker is from, as its folder says, and how much of a pair it is given.
    assert record["settings"]["reranker_source"] == SOURCE.strip() == summary["reranker_source"]
    assert record["settings"]["reranker_tokens"] == retrieval.RERANKER_TOKENS == 512
    again = baseline.rescore(
        argparse.Namespace(questions=tmp_path / "questions.jsonl", out=tmp_path / "reranked")
    )
    assert (again["reranker"], again["rerank_depth"], again["reranker_source"]) == (
        "tiny-reranker",
        3,
        SOURCE.strip(),
    )
    assert summary["all"]["questions_with_a_pair_cut_for_the_reranker"] == 0
    # Other weights under the same name are another reranker: the run is not resumed.
    (folder / "model.onnx").write_bytes(b"other weights")
    with pytest.raises(SystemExit, match=r"different: inputs\.reranker"):
        run(tmp_path, monkeypatch, "reranked", [asks], rerank=folder, rerank_depth=3, top_k=1)
    (folder / "model.onnx").write_bytes(b"stand-in")
    # So is another depth.
    with pytest.raises(SystemExit, match=r"different: settings\.rerank_depth"):
        run(tmp_path, monkeypatch, "reranked", [asks], rerank=folder, rerank_depth=2, top_k=1)


def test_pairs_cut_for_the_reranker_are_counted_in_the_row_they_were_cut_in(
    folder, tmp_path, monkeypatch
):
    monkeypatch.setattr(retrieval, "RERANKER_TOKENS", 12)
    questions = [a_question(), a_question(id="q-2", text="bill")]
    _, rows, summary, _ = run(tmp_path, monkeypatch, "cut", questions, rerank=folder)
    # Three documents each time; every one is longer than twelve tokens with the question.
    assert [row["pairs_cut_for_the_reranker"] for row in rows] == [3, 3]
    assert summary["all"]["questions_with_a_pair_cut_for_the_reranker"] == 2


def test_options_that_cannot_run_stop_before_anything_is_written(folder, tmp_path, monkeypatch):
    asks = [a_question()]
    stops = {
        "depth-alone": ({"rerank_depth": 7}, "--rerank-depth is given without --rerank"),
        "too-shallow": (
            {"rerank": folder, "rerank_depth": 1},
            "--rerank-depth 1 is below --top-k 2",
        ),
        "no-folder": ({"rerank": tmp_path / "missing"}, "is not a folder"),
        "no-weights": ({"rerank": tmp_path}, r"model\.onnx is not there"),
        "fused": ({"sections": True, "retriever": "hybrid"}, "keyword search only"),
    }
    for name, (options, message) in stops.items():
        with pytest.raises(SystemExit, match=message):
            run(tmp_path, monkeypatch, name, asks, **options)
        assert not (tmp_path / name / "run.json").exists()
    # A folder with no note of where its files are from is not a reranker to run with.
    (folder / "SOURCE").rename(folder / "elsewhere")
    with pytest.raises(SystemExit, match="where this reranker is from is not known"):
        run(tmp_path, monkeypatch, "no-note", asks, rerank=folder)
    assert not (tmp_path / "no-note" / "run.json").exists()
    (folder / "elsewhere").rename(folder / "SOURCE")
    # The depth is the default where none is given, and is recorded as used.
    record, _, _, _ = run(tmp_path, monkeypatch, "default-depth", asks, rerank=folder)
    assert record["settings"]["rerank_depth"] == retrieval.RERANK_DEPTH == 50


def test_the_depth_recorded_is_the_depth_the_search_is_asked_for(folder, tmp_path, monkeypatch):
    asked: list[int] = []
    search = retrieval.KeywordIndex.search

    def counted(self, query: str, k: int = 5):
        asked.append(k)
        return search(self, query, k)

    monkeypatch.setattr(retrieval.KeywordIndex, "search", counted)
    record, _, _, _ = run(
        tmp_path, monkeypatch, "deep", [a_question()], rerank=folder, rerank_depth=7
    )
    assert asked == [7] and record["settings"]["rerank_depth"] == 7
    asked.clear()
    record, _, _, _ = run(tmp_path, monkeypatch, "default", [a_question()], rerank=folder)
    assert asked == [50] and record["settings"]["rerank_depth"] == 50


def test_a_run_counts_the_questions_cut_for_the_reranker(folder, tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "RERANKER_TOKENS", 8)
    long = a_question(id="q-long", key="long", text="roaming spain price bill the a")
    short = a_question(text="roaming spain")
    _, rows, summary, _ = run(tmp_path, monkeypatch, "long", [short, long], rerank=folder)
    assert "question_cut_for_the_reranker" not in rows[0]
    assert rows[1]["question_cut_for_the_reranker"] is True
    assert summary["all"]["questions_cut_for_the_reranker"] == 1


def test_the_summary_gives_the_wait_for_the_search_and_the_first_token_together():
    def row(search: float, first: float | None) -> dict:
        return {
            "type": "lookup", "wording": "template", "expected": "answer", "correct": True,
            "right_action": True, "failure": None, "search_s": search, "first_token_s": first,
        }  # fmt: skip

    rows = [row(second / 1000, 1.0) for second in range(1, 101)] + [row(9.0, None)]
    every = baseline.summarise(rows)["all"]
    # Thousandths of a second are kept for the search: keyword search takes less than a hundredth.
    assert (every["median_search_s"], every["p95_search_s"]) == (0.051, 0.096)
    # The row with no first token is in the search figures and not in the sum.
    assert every["p95_search_and_first_token_s"] == 1.1
    # A run made before the search was timed has none of the three.
    before = [{k: v for k, v in one.items() if k != "search_s"} for one in rows]
    assert not {"median_search_s", "p95_search_s", "p95_search_and_first_token_s"} & set(
        baseline.summarise(before)["all"]
    )


def test_the_text_a_hit_showed_is_read_back_by_path_and_section(tmp_path):
    kb = small_kb(tmp_path)
    whole = retrieval.shown_text(kb, "docs/terms/mobile.md")
    assert whole == TERMS.strip() and "Cooling-off" in whole
    second = retrieval.shown_text(kb, "docs/terms/mobile.md", 2)
    assert second == sections(TERMS.strip())[1] and "Cooling-off" not in second


def load(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parent.parent / "scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_report_names_what_was_put_over_or_under_the_search():
    report = load("build_report")
    assert report.searched_with({}) == "keyword search"
    # Dense search here is over whole documents, and its name says so.
    assert report.searched_with({"retriever": "dense"}) == "whole-document dense search"
    assert (
        report.searched_with({"retriever": "hybrid"})
        == "keyword fused with whole-document dense search"
    )
    assert report.searched_with({"retriever": "another"}) == "another"
    assert (
        report.searched_with({"retriever": "keyword", "by_section": True})
        == "keyword search, by section"
    )
    told = report.searched_with({"retriever": "keyword", "reranker": "tiny", "rerank_depth": 50})
    assert told == "keyword search, best 50 reranked by tiny"
    assert report.facts_retrieved({"all_needs_retrieved": 0.829}) == "82.9%"
    by_section = {"all_needs_retrieved": 0.823, "all_needs_retrieved_from_whole_documents": 0.814}
    assert report.facts_retrieved(by_section) == "81.4% to 82.3%"
    every = {
        "questions": 300, "correct": 0.7, "right_action": 0.8, "all_needs_retrieved": 0.8,
        "correct_when_all_needs_retrieved": 0.85, "median_first_token_s": 2.7,
        "p95_first_token_s": 4.3, "failures": 0,
    }  # fmt: skip
    run = {"all": every, "prompt": "baseline", "thinking": True}
    text = report.answering({"run": run})
    assert "| run | baseline, thinking on | keyword search |" in text
    # A run that thinks is named with the limit on its output, which its record holds.
    limited = run | {"produced_by": {"settings": {"max_reply_tokens": 2348}}}
    text = report.answering({"run": limited})
    assert (
        "| run | baseline, thinking on, output limited to 2,348 tokens | keyword search |" in text
    )
    assert report.prompted_with(limited | {"thinking": False}) == "baseline"


def test_a_reranker_is_fetched_into_a_folder_with_a_note_of_where_it_is_from(tmp_path):
    fetcher = load("fetch_reranker")
    asked: list[str] = []
    files = {"onnx/model.onnx": b"weights", "tokenizer.json": b"{}"}

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        path = request.url.path.split("/resolve/abc123/")[1]
        return httpx.Response(200, content=files[path]) if path in files else httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    out = tmp_path / "models" / "tiny"
    note = fetcher.fetch("someone/tiny", "abc123", "onnx/model.onnx", out, client)
    assert asked == [
        "https://huggingface.co/someone/tiny/resolve/abc123/onnx/model.onnx",
        "https://huggingface.co/someone/tiny/resolve/abc123/tokenizer.json",
    ]
    assert (out / "model.onnx").read_bytes() == b"weights"
    assert (out / "tokenizer.json").read_bytes() == b"{}"
    assert (out / "SOURCE").read_text() == note
    assert note.splitlines()[:2] == ["repository: someone/tiny", "revision: abc123"]
    assert "model.onnx: onnx/model.onnx sha256 " + hashlib.sha256(b"weights").hexdigest() in note
    # A folder that is there is not written over, and a file that cannot be had leaves none.
    with pytest.raises(SystemExit, match="already there"):
        fetcher.fetch("someone/tiny", "abc123", "onnx/model.onnx", out, client)
    with pytest.raises(SystemExit, match="gave 404 for onnx/other.onnx"):
        fetcher.fetch("someone/tiny", "abc123", "onnx/other.onnx", tmp_path / "none", client)
    assert not (tmp_path / "none").exists() and not (tmp_path / "none.part").exists()


def test_a_reranker_is_compared_on_development_questions_only(tmp_path, monkeypatch):
    compare = load("compare_retrievers")
    argv = ["compare_retrievers.py", "--questions", str(tmp_path / "q.jsonl")]
    monkeypatch.setattr("sys.argv", [*argv, "--rerank", str(tmp_path)])
    with pytest.raises(SystemExit, match="development questions only"):
        compare.main()
    monkeypatch.setattr("sys.argv", [*argv, "--rerank", str(tmp_path), "--split", "held_out"])
    with pytest.raises(SystemExit, match="development questions only"):
        compare.main()
    # More is not reranked than the result's name says.
    shallow = ["--rerank", str(tmp_path), "--split", "development", "--rerank-depth", "5"]
    monkeypatch.setattr("sys.argv", [*argv, *shallow, "--depths", "5", "10"])
    with pytest.raises(SystemExit, match="below the deepest of --depths"):
        compare.main()


def test_the_questions_a_comparison_measures_are_chosen_and_told(tmp_path):
    compare = load("compare_retrievers")
    asked = [
        a_question(id="q-1", key="a"),
        a_question(id="q-2", key="b", type="compare"),
        a_question(id="q-3", key="c", split="held_out"),
        a_question(id="q-4", key="d", needs=[]),
        a_question(id="q-5", key="e"),
    ]
    kept = compare.chosen(asked, "development", {"b"}, 0, 1)
    assert [q["id"] for q in kept] == ["q-1", "q-5"]
    assert [q["id"] for q in compare.chosen(asked, None, set(), 0, 1)] == [
        "q-1",
        "q-2",
        "q-3",
        "q-5",
    ]
    drawn = compare.chosen(asked, None, set(), 2, 1)
    assert len(drawn) == 2 and drawn == compare.chosen(list(reversed(asked)), None, set(), 2, 1)
    kb = small_kb(tmp_path)
    file = tmp_path / "questions.jsonl"
    file.write_text("\n".join(json.dumps(q) for q in asked) + "\n")
    args = argparse.Namespace(
        questions=file, kb=kb, split="development", not_in=file, sample=0, seed=1, depths=[5],
        rerank=[], rerank_depth=50, wording=None, expected=None,
    )  # fmt: skip
    plain = {"keyword": compare.index_of(KeywordIndex(kb))}
    told = compare.measured_on(args, asked[:2], plain)
    assert (
        told["questions"]
        == baseline.provenance.file_hash(file)
        == told["answer_keys_left_out_from"]
    )
    assert (told["questions_measured"], told["of_each_kind"]) == (2, {"compare": 1, "lookup": 1})
    assert (told["split"], told["rerankers"], told["rerank_depth"]) == ("development", {}, None)
    folder = tmp_path / "some-reranker"
    folder.mkdir()
    (folder / "model.onnx").write_bytes(b"weights")
    args.rerank, args.rerank_depth = [folder], 20
    told = compare.measured_on(args, asked[:2], plain)
    assert told["rerankers"] == {"some-reranker": baseline.provenance.file_hash(folder)}
    assert told["rerank_depth"] == 20
    # Nothing is said of wording or of an expected action where neither was asked for.
    assert "wording_files" not in told and "expected" not in told
    # The record says how deep the one search went, and that a shallower figure is cut
    # from it.
    args.depths = [5, 20, 10]
    told = compare.measured_on(args, asked[:2], plain)
    assert (told["depths"], told["searched_to_depth"]) == ([5, 20, 10], 20)
    assert told["shallower_depths"] == compare.CUT_FROM_ONE_SEARCH
    assert "the best of that one search, cut to the depth" in told["shallower_depths"]


def as_asked(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A small knowledge base, five questions and a wording file that rewords two of them."""
    kb = small_kb(tmp_path)
    bill, roaming = need("policy.bill.day", 1), need("roaming.spain.price", 0)
    asked = [
        a_question(id="q-1", key="a"),
        a_question(id="q-2", key="b", text="When is the bill sent?", needs=[bill]),
        # A request to be handed over that rests on a fact.
        a_question(id="q-3", key="c", type="hand_off", expected="hand_off",
                   text="I want to speak to someone about roaming in Spain", needs=[roaming]),
        a_question(id="q-4", key="d", type="out_of_scope", expected="decline", needs=[]),
        a_question(id="q-5", key="e", split="held_out"),
    ]  # fmt: skip
    questions = tmp_path / "generation.jsonl"
    questions.write_text("".join(json.dumps(q) + "\n" for q in asked))
    # The reworded question no longer has the words of the page that answers it.
    reworded = [
        {"id": "q-1", "text": "Is roaming in Spain free on my plan?"},
        {"id": "q-5", "text": "Is roaming in Spain free on my plan?"},
    ]
    wording = tmp_path / "reworded.jsonl"
    wording.write_text("".join(json.dumps(row) + "\n" for row in reworded))
    return kb, questions, wording


def compared(compare, monkeypatch, capsys, *options: str) -> dict:
    monkeypatch.setattr("sys.argv", ["compare_retrievers.py", "--retrievers", "keyword", *options])
    compare.main()
    return json.loads(capsys.readouterr().out)


def test_a_comparison_reads_the_questions_as_an_answering_run_asks_them(
    tmp_path, monkeypatch, capsys
):
    compare = load("compare_retrievers")
    kb, questions, wording = as_asked(tmp_path)
    given = ["--kb", str(kb), "--questions", str(questions), "--split", "development"]
    given += ["--depths", "1", "3"]
    plain = compared(compare, monkeypatch, capsys, *given)
    # As generated, each of the three questions that rest on a fact finds its page first.
    assert plain["measured_on"]["questions_measured"] == 3
    assert plain["searches"]["keyword"]["coverage_at_1"] == 1.0
    assert "wording_files" not in plain["measured_on"]
    assert "of_each_wording" not in plain["measured_on"]
    asked = compared(compare, monkeypatch, capsys, *given, "--wording", str(wording))
    told = asked["measured_on"]
    assert told["wording_files"] == {"wording": baseline.provenance.file_hash(wording)}
    assert told["of_each_wording"] == {"reworded": 1, "template": 1, "written by hand": 1}
    assert (
        told["questions_measured"] == 3 and told["questions"] == plain["measured_on"]["questions"]
    )
    # The reworded question finds the roaming page first, which does not state its fact.
    assert asked["searches"]["keyword"]["coverage_at_1"] == 0.6667
    assert asked["searches"]["keyword"]["coverage_at_3"] == 1.0
    # The questions a run's summary counts as answerable leave out the hand-over.
    answerable = compared(
        compare, monkeypatch, capsys, *given, "--wording", str(wording), "--expected", "answer"
    )
    assert answerable["measured_on"]["expected"] == "answer"
    assert answerable["measured_on"]["of_each_wording"] == {"reworded": 1, "template": 1}
    assert answerable["searches"]["keyword"]["coverage_at_1"] == 0.5
    assert answerable["measured_with"]["options"]["expected"] == "answer"
    # The wording files are read by the answering runs' own reader, with its stops.
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps({"id": "q-9", "text": "Something else?"}) + "\n")
    monkeypatch.setattr("sys.argv", ["compare_retrievers.py", *given, "--wording", str(other)])
    with pytest.raises(SystemExit, match="rewords none of the questions"):
        compare.main()
    # The file holds held-out questions too, so with wording files a split is asked for.
    no_split = ["--kb", str(kb), "--questions", str(questions), "--wording", str(wording)]
    monkeypatch.setattr("sys.argv", ["compare_retrievers.py", *no_split])
    with pytest.raises(SystemExit, match="With --wording, give --split"):
        compare.main()
    nothing = [*given, "--expected", "hand_off", "--not-in", str(questions)]
    monkeypatch.setattr("sys.argv", ["compare_retrievers.py", *nothing])
    with pytest.raises(SystemExit, match="No question is left to measure"):
        compare.main()


def test_each_share_of_a_comparison_has_its_count_beside_it(tmp_path, monkeypatch, capsys):
    compare = load("compare_retrievers")
    kb, questions, wording = as_asked(tmp_path)
    given = ["--kb", str(kb), "--questions", str(questions), "--split", "development"]
    given += ["--depths", "1", "3", "--wording", str(wording), "--sections"]
    measured = compared(compare, monkeypatch, capsys, *given)
    whole = measured["searches"]["keyword"]
    # Two of the three questions find the page that states their fact first, and all
    # three have it in the best three.
    assert (whole["questions"], whole["coverage_at_1"]) == (3, 0.6667)
    assert whole["coverage_at_1_counted"] == {"count": 2, "of": 3}
    assert whole["coverage_at_3_counted"] == {"count": 3, "of": 3}
    assert whole["any_relevant_at_1_counted"] == {"count": 2, "of": 3}
    # No question has a trap: the share is not given, and its count says out of none.
    assert whole["trap_at_1"] is None and whole["trap_at_1_counted"] == {"count": 0, "of": 0}
    # Every name an earlier result has is still there, with the value it had.
    assert [name for name in whole if not name.endswith("_counted")] == [
        *("questions", "ms_per_question"),
        *("coverage_at_1", "any_relevant_at_1", "trap_at_1", "questions_with_a_trap"),
        *("coverage_at_3", "any_relevant_at_3", "trap_at_3"),
    ]
    assert (whole["coverage_at_3"], whole["any_relevant_at_1"]) == (1.0, 0.6667)
    cut = measured["searches"]["keyword, by section"]
    assert "coverage_at_1_from_whole_documents_counted" in cut
    assert "questions_with_a_section_at_1" in cut and "documents_cut_into_sections" in cut
    # Each count gives the share beside it, in every search.
    for search in measured["searches"].values():
        counts = {name: value for name, value in search.items() if name.endswith("_counted")}
        assert len(counts) == 2 * (4 if "documents_cut_into_sections" in search else 3)
        for name, told in counts.items():
            share = search[name.removesuffix("_counted")]
            assert set(told) == {"count", "of"} and type(told["count"]) is int
            assert share == (round(told["count"] / told["of"], 4) if told["of"] else None)
    # What the figures rest on is said with what they were measured on.
    notes = measured["measured_on"]["read_with"]
    assert notes[:2] == list(compare.READ_WITH) and len(notes) == 3
    assert "under the same name ending `_counted`" in notes[0]
    assert "machine-reworded form" in notes[1] and "that rewording's known error" in notes[1]
    # The time is said of the searches that were made: both are keyword searches, which
    # call no model, and nothing is said of an embedding model or a reranker.
    assert notes[2] == (f"{compare.TIMED} No model is called by: keyword; keyword, by section.")
    assert "`ms_per_question` is the time a search took as this process measured it" in notes[2]
    assert "It is not the wait of a customer: no chat model is called" in notes[2]
    assert list(measured) == ["measured_on", "searches", "measured_with"]


def test_a_trap_is_counted_out_of_the_questions_that_have_one(tmp_path):
    compare = load("compare_retrievers")
    kb = small_kb(tmp_path)
    records = [json.loads(line) for line in (kb / "manifest.jsonl").read_text().splitlines()]
    relevance = DocumentIndex([record | {"doc_id": record["path"]} for record in records])
    # The page about the bill states the value that is this question's trap. It is not
    # the first page found, and is among the best three.
    trapped = a_question(id="q-1", traps=[{"atom": "policy.bill.day", "value": 1}])
    plain = a_question(id="q-2", text="When is the bill sent?", needs=[need("policy.bill.day", 1)])
    search = compare.measure(KeywordIndex(kb), [trapped, plain], relevance, [1, 3])
    assert search["questions_with_a_trap"] == 1
    assert (search["trap_at_1"], search["trap_at_1_counted"]) == (0.0, {"count": 0, "of": 1})
    assert (search["trap_at_3"], search["trap_at_3_counted"]) == (1.0, {"count": 1, "of": 1})
    assert search["coverage_at_1_counted"] == {"count": 2, "of": 2}
    # Whole documents alone: nothing is said of sections.
    assert not any("whole_documents" in name or "section" in name for name in search)


def test_a_comparison_is_kept_with_its_options_indexes_and_libraries(tmp_path, monkeypatch, capsys):
    compare = load("compare_retrievers")
    monkeypatch.setattr(compare, "commit", lambda: "abc")
    kb, questions, wording = as_asked(tmp_path)
    out = tmp_path / "kept" / "compared.json"
    given = ["--kb", str(kb), "--questions", str(questions), "--split", "development"]
    given += ["--wording", str(wording), "--depths", "1", "--sections", "--out", str(out)]
    printed = compared(compare, monkeypatch, capsys, *given)
    kept = json.loads(out.read_text())
    assert kept == printed and list(kept) == ["measured_on", "searches", "measured_with"]
    assert kept["measured_on"]["commit"] == "abc"
    assert kept["measured_on"]["searched_to_depth"] == 1
    made = kept["measured_with"]
    assert made["options"] == {
        "kb": str(kb),
        "questions": str(questions),
        "wording": [str(wording)],
        "split": "development",
        "expected": None,
        "not_in": None,
        "retrievers": ["keyword"],
        "sections": True,
        "rerank": [],
        # Nothing was reranked, so the option's own value is not given as if it were used.
        "rerank_depth": None,
        "depths": [1],
        "sample": 0,
        "seed": 1,
    }
    ranking = {"k1": 1.2, "b": 0.75, "method": "lucene", "idf_method": "lucene"}
    ranking |= {"stopwords": "en", "stemmer": "english"}
    assert KeywordIndex(kb).settings() == ranking
    # Three documents, and four entries where the one with two sections is cut.
    assert made["indexes"] == {
        "keyword": {"index_entries": 3, "documents": 3, "bm25": ranking},
        "keyword, by section": {
            "index_entries": 4,
            "documents": 3,
            "bm25": ranking,
            "documents_cut_into_sections": 1,
        },
    }
    assert set(made["worked_out_with"]) == {"python", *compare.LIBRARIES}
    assert made["worked_out_with"]["bm25s"] == compare.importlib.metadata.version("bm25s")
    # A path in the data folder is written as a command writes it.
    monkeypatch.setenv("CHIHOZHWA_DATA_DIR", str(tmp_path / "store"))
    assert compare.as_given(tmp_path / "store" / "runs" / "one") == "data/runs/one"
    assert compare.as_given(tmp_path / "elsewhere") == str(tmp_path / "elsewhere")


def test_a_comparison_is_never_written_over_and_only_kept_from_a_commit(tmp_path, monkeypatch):
    compare = load("compare_retrievers")
    kb, questions, _ = as_asked(tmp_path)
    given = ["compare_retrievers.py", "--retrievers", "keyword", "--kb", str(kb)]
    given += ["--questions", str(questions), "--split", "development", "--depths", "1"]
    earlier = tmp_path / "earlier.json"
    earlier.write_text("kept")
    monkeypatch.setattr(compare, "commit", lambda: "abc")
    monkeypatch.setattr("sys.argv", [*given, "--out", str(earlier)])
    with pytest.raises(SystemExit, match="is already there, and is not written over"):
        compare.main()
    assert earlier.read_text() == "kept"
    # A result that is kept has to be measured by code that can be found again.
    for at in ("abc-changed", None):
        monkeypatch.setattr(compare, "commit", lambda at=at: at)
        other = tmp_path / "other.json"
        monkeypatch.setattr("sys.argv", [*given, "--out", str(other)])
        with pytest.raises(SystemExit, match="nothing changed"):
            compare.main()
        assert not other.exists()
    # Without --out nothing is kept, and a changed checkout can still measure.
    monkeypatch.setattr("sys.argv", given)
    compare.main()


class WordEmbedder:
    """Stands in for the embedding model: a text is the count of each of a few words."""

    model = "stand-in-embedder"
    words = ("roaming", "bill", "termination", "cooling")

    def embed(self, texts: list[str]) -> np.ndarray:
        counted = [[1.0 + text.lower().count(word) for word in self.words] for text in texts]
        matrix = np.asarray(counted, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def test_a_dense_and_a_fused_search_are_recorded_with_what_they_rank_with(tmp_path, monkeypatch):
    compare = load("compare_retrievers")
    kb = small_kb(tmp_path)
    keywords = KeywordIndex(kb)
    # One of the three documents is longer than what is embedded of a document.
    monkeypatch.setattr(retrieval, "MAX_EMBEDDED_CHARS", 60)
    monkeypatch.setattr(compare, "MAX_EMBEDDED_CHARS", 60)
    dense = DenseIndex(keywords, WordEmbedder(), None)
    assert dense.search("How much is roaming?", 1)[0].path == "docs/terms/roaming.md"
    embedding = {
        "model": "stand-in-embedder",
        "context": retrieval.EMBEDDING_CTX,
        "documents_cut_before_embedding": 1,
        "cut_to_characters": 60,
        "not_recorded": "the embedding model's digest, and the hash of the saved embeddings",
    }
    # Dense search ranks by no keyword, and is recorded with no keyword settings.
    assert compare.index_of(dense) == {"index_entries": 3, "documents": 3, "embedding": embedding}
    fused = compare.index_of(HybridIndex(keywords, dense))
    assert fused == {
        "index_entries": 3,
        "documents": 3,
        "bm25": keywords.settings(),
        "embedding": embedding,
        "fusion": {"method": "reciprocal rank fusion", "constant": 60, "depth": 50},
    }
    # The depth is the fused search's own, where it was built with another.
    assert compare.index_of(HybridIndex(keywords, dense, depth=20))["fusion"]["depth"] == 20
    # Keyword search is recorded with neither.
    assert set(compare.index_of(keywords)) == {"index_entries", "documents", "bm25"}


def test_the_note_on_a_searchs_time_says_what_that_search_calls(tmp_path, monkeypatch, capsys):
    compare = load("compare_retrievers")
    kb, questions, _ = as_asked(tmp_path)
    made = []

    def stand_in(name: str, kb_dir: Path, **options):
        """The searches as the command builds them, with a stand-in for the embedding model."""
        made.append(name)
        keywords = KeywordIndex(kb_dir)
        if name == "keyword":
            return keywords
        dense = DenseIndex(keywords, WordEmbedder(), None)
        return dense if name == "dense" else HybridIndex(keywords, dense)

    monkeypatch.setattr(compare, "make_retriever", stand_in)
    given = ["compare_retrievers.py", "--kb", str(kb), "--questions", str(questions)]
    given += ["--split", "development", "--depths", "1"]
    monkeypatch.setattr("sys.argv", [*given, "--retrievers", "dense", "hybrid"])
    compare.main()
    note = json.loads(capsys.readouterr().out)["measured_on"]["read_with"][-1]
    assert made == ["dense", "hybrid"]
    # Every question of a dense or fused search is sent to the embedding model: the note
    # does not say that no model is called, or that nothing is sent or received.
    assert note == (
        f"{compare.TIMED} Every question is sent to the embedding model and its answer "
        "waited for, a request to the model's server, and that wait is in the time of: "
        "dense (stand-in-embedder); hybrid (stand-in-embedder)."
    )
    assert "No model is called" not in note and "nothing is sent or received" not in note
    # With keyword search beside them, each is said for the search it holds for.
    monkeypatch.setattr("sys.argv", [*given, "--retrievers", "keyword", "dense"])
    compare.main()
    note = json.loads(capsys.readouterr().out)["measured_on"]["read_with"][-1]
    assert "No model is called by: keyword. Every question is sent" in note
    assert note.endswith("in the time of: dense (stand-in-embedder).")
    # A reranked search: the first search under it calls no model, and the reranker reads
    # every pair. It is not among the searches that call none.
    first = KeywordIndex(kb)

    class Stand:
        source = "repository: someone/tiny"

    name = "keyword, best 20 reranked by tiny"
    indexes = {
        "keyword": compare.index_of(first),
        name: compare.index_of(RerankedIndex(first, Stand(), 20)),
    }
    note = compare.timed(indexes)
    assert note == (
        f"{compare.TIMED} No model is called by: keyword. A reranker reads every pair of "
        "question and document in this process, after the first search, and that is in the "
        f"time of: {name}."
    )
    # A reranker over a dense search is said under both.
    dense = DenseIndex(first, WordEmbedder(), None)
    both = compare.timed({"reranked dense": compare.index_of(RerankedIndex(dense, Stand(), 20))})
    assert "No model is called by" not in both
    assert "in the time of: reranked dense (stand-in-embedder)." in both
    assert both.endswith("that is in the time of: reranked dense.")


def test_a_reranked_search_is_recorded_with_the_index_under_it(tmp_path):
    compare = load("compare_retrievers")
    kb = small_kb(tmp_path)
    first = KeywordIndex(kb)

    class Stand:
        source = "repository: someone/tiny"

    told = compare.index_of(RerankedIndex(first, Stand(), 20))
    assert told["index_entries"] == 3 and told["bm25"] == first.settings()
    assert told["reranker_source"] == "repository: someone/tiny"
    assert told["reranker_tokens"] == retrieval.RERANKER_TOKENS
