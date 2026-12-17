"""Check the question sets before anything is measured with them.

A question set can be wrong in ways that make every later number meaningless. This
script measures three of them, with keyword search (BM25) and no language model:

1. Shared wording. The documents and the questions are written from the same facts. If
   keyword search finds a relevant document almost every time, the questions are
   echoing the documents, and the set cannot tell a good retriever from a bad one.
2. Guessable answers. A yes/no question is right half the time by chance. The floor for
   each type of question is computed from the answer keys alone.
3. Uneven splits. The held-out questions should be about as hard as the development
   ones.

It also reports how often an out-of-date document is ranked into the top results for a
question whose answer has changed.

Build the inputs first:

    uv run python -m chihozhwagroup.kb --out data/kb
    uv run python -m chihozhwagroup.questions --out data/questions

Then:

    uv run python scripts/check_question_sets.py --out check.json --show 20

`--show N` prints N questions with their top results, to be read by eye.
`--retrieval FILE` measures another file of questions against the same documents, for
example the reworded questions written by `chihozhwagroup.rewording`.
"""

import argparse
import html
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

import bm25s
import ir_measures
import pdfplumber
import Stemmer
from ir_measures import RR, Success

from chihozhwagroup.config import data_path
from chihozhwagroup.questions import DocumentIndex

TOP = 10
K = 5


def read_document(root: Path, record: dict) -> str:
    path = root / record["path"]
    if record["format"] == "pdf":
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() for page in pdf.pages)
    text = path.read_text(encoding="utf-8")
    if record["format"] == "html":
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return text


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def by_group(questions: list[dict], values: dict[str, dict[str, float]]) -> dict:
    """Average each per-question measure overall, by split, and by type within split."""
    groups: dict[str, list[dict]] = {"all": questions}
    for question in questions:
        groups.setdefault(question["split"], []).append(question)
        groups.setdefault(f"{question['split']}/{question['type']}", []).append(question)
    measures = sorted({name for per_question in values.values() for name in per_question})
    return {
        group: {"questions": len(members)}
        | {
            name: mean([values[q["id"]][name] for q in members if name in values[q["id"]]])
            for name in measures
        }
        for group, members in sorted(groups.items())
    }


def retrieval_check(kb_dir: Path, questions: list[dict], show: int, seed: int) -> dict:
    # A question to decline rests on no fact, so there is no document to find for it.
    nothing_to_find = sum(1 for question in questions if not question["needs"])
    questions = [question for question in questions if question["needs"]]
    if not questions:
        raise SystemExit("None of these questions rests on a fact, so there is nothing to find.")
    records = rows(kb_dir / "manifest.jsonl")
    index = DocumentIndex(records)
    by_id = {record["doc_id"]: record for record in records}
    doc_ids = [record["doc_id"] for record in records]
    texts = [read_document(kb_dir, record) for record in records]

    stemmer = Stemmer.Stemmer("english")
    doc_tokens = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False)
    retriever = bm25s.BM25(k1=1.2, b=0.75)
    retriever.index(doc_tokens, show_progress=False)
    query_tokens = bm25s.tokenize(
        [q["text"] for q in questions], stopwords="en", stemmer=stemmer, show_progress=False
    )
    ranked, scores = retriever.retrieve(query_tokens, k=TOP, show_progress=False)

    # Words of each document and question, for the overlap measure.
    words = re.compile(r"[a-z0-9£]+")
    doc_words = [set(stemmer.stemWords(words.findall(text.lower()))) for text in texts]
    position = {doc_id: i for i, doc_id in enumerate(doc_ids)}
    rng = random.Random(seed)

    values: dict[str, dict[str, float]] = {}
    qrels, run = [], []
    relevant_counts = []
    for row, question in enumerate(questions):
        relevant = index.relevant(question["needs"])
        relevant_counts.append(len(relevant))
        top = [doc_ids[i] for i in ranked[row]]
        qrels += [ir_measures.Qrel(question["id"], doc_id, 1) for doc_id in relevant]
        run += [
            ir_measures.ScoredDoc(question["id"], doc_id, float(score))
            for doc_id, score in zip(top, scores[row], strict=True)
        ]
        covered = set().union(*(relevant.get(doc_id, set()) for doc_id in top[:K]))
        needs = len(question["needs"])
        measured = {
            "needs_covered_at_5": len(covered) / needs,
            "all_needs_covered_at_5": float(len(covered) == needs),
            "relevant_in_top_5": sum(1 for doc_id in top[:K] if doc_id in relevant) / K,
            "stale_in_top_5": sum(1 for d in top[:K] if by_id[d]["status"] == "stale") / K,
        }
        if question["traps"]:
            traps = index.relevant(
                [trap | {"item": None, "announced": False} for trap in question["traps"]]
            )
            # A trap document states an earlier value of a fact the answer rests on.
            measured["trap_in_top_5"] = float(any(doc_id in traps for doc_id in top[:K]))
            measured["trap_ranked_first"] = float(top[0] in traps)
            measured["trap_share_of_top_5"] = sum(1 for d in top[:K] if d in traps) / K
        asked = set(stemmer.stemWords(words.findall(question["text"].lower())))
        if asked and relevant:
            inside = rng.sample(sorted(relevant), min(10, len(relevant)))
            outside = [d for d in rng.sample(doc_ids, 20) if d not in relevant][:10]
            measured["question_words_in_relevant_documents"] = statistics.fmean(
                len(asked & doc_words[position[d]]) / len(asked) for d in inside
            )
            measured["question_words_in_other_documents"] = statistics.fmean(
                len(asked & doc_words[position[d]]) / len(asked) for d in outside
            )
        values[question["id"]] = measured

    for result in ir_measures.iter_calc([Success @ 1, Success @ K, Success @ TOP, RR], qrels, run):
        name = {
            f"Success@{K}": "any_relevant_in_top_5",
            "Success@1": "relevant_ranked_first",
            f"Success@{TOP}": "any_relevant_in_top_10",
            "RR": "reciprocal_rank",
        }[str(result.measure)]
        values[result.query_id][name] = result.value
    for question in questions:
        for name in ("any_relevant_in_top_5", "relevant_ranked_first", "any_relevant_in_top_10"):
            values[question["id"]].setdefault(name, 0.0)
        values[question["id"]].setdefault("reciprocal_rank", 0.0)

    if show:
        for question in rng.sample(questions, show):
            relevant = index.relevant(question["needs"])
            print(f"\n[{question['type']}] {question['text']}  =>  {question['answer_text']}")
            for i in ranked[questions.index(question)][:K]:
                record = by_id[doc_ids[i]]
                mark = "relevant" if record["doc_id"] in relevant else "        "
                print(f"   {mark} {record['status']:7} {record['doc_id']}  ({record['title']})")

    return {
        "documents": len(records),
        "questions": len(questions),
        "left_out_with_no_fact_to_find": nothing_to_find,
        "relevant_documents_per_question": {
            "median": statistics.median(relevant_counts),
            "smallest": min(relevant_counts),
            "largest": max(relevant_counts),
        },
        "bm25": {"k1": 1.2, "b": 0.75, "stemmer": "english", "stopwords": "en"},
        "results": by_group(questions, values),
    }


def chance_check(questions: list[dict]) -> dict:
    """What a guesser scores on each type, from the answer keys alone."""
    found = {}
    for kind in sorted({q["type"] for q in questions}):
        members = [q for q in questions if q["type"] == kind]
        answers = Counter(json.dumps(q["answer"]) for q in members)
        answer, count = answers.most_common(1)[0]
        entry = {
            "questions": len(members),
            "distinct_answers": len(answers),
            "most_common_answer": json.loads(answer),
            "share_with_most_common_answer": round(count / len(members), 4),
        }
        if kind == "compare":
            # The key is compare:<field>:<first named>:<second named>.
            first = sum(1 for q in members if q["answer"] == q["key"].split(":")[2])
            same = sum(1 for q in members if q["answer"] == "same")
            entry["share_first_named"] = round(first / len(members), 4)
            entry["share_second_named"] = round((len(members) - first - same) / len(members), 4)
            entry["share_the_same"] = round(same / len(members), 4)
        found[kind] = entry
    expected = Counter(q["expected"] for q in questions)
    return {
        "by_type": found,
        "expected": dict(expected),
        "score_for_always_declining": round(expected["decline"] / len(questions), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--questions", type=data_path, default="data/questions")
    parser.add_argument("--retrieval", type=data_path, help="questions to rank documents for")
    parser.add_argument("--out", type=data_path, help="write the full result here as JSON")
    parser.add_argument("--show", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    result = {
        "kb_content_sha256": json.loads((args.kb / "manifest.json").read_text())["content_sha256"],
        "questions_content_sha256": json.loads((args.questions / "manifest.json").read_text())[
            "content_sha256"
        ],
        "retrieval": retrieval_check(
            args.kb,
            rows(args.retrieval or args.questions / "retrieval.jsonl"),
            args.show,
            args.seed,
        ),
        "chance": chance_check(rows(args.questions / "generation.jsonl")),
    }
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    columns = (
        "any_relevant_in_top_5",
        "all_needs_covered_at_5",
        "relevant_ranked_first",
        "stale_in_top_5",
        "trap_in_top_5",
        "question_words_in_relevant_documents",
        "question_words_in_other_documents",
    )
    print("\n| Group | Questions | " + " | ".join(c.replace("_", " ") for c in columns) + " |")
    print("|---|---|" + "---|" * len(columns))
    for group, measured in result["retrieval"]["results"].items():
        # A group with no trap question has no trap measure.
        cells = ["" if measured.get(c) is None else f"{measured[c]:.3f}" for c in columns]
        print(f"| {group} | {measured['questions']} | " + " | ".join(cells) + " |")
    left_out = result["retrieval"]["left_out_with_no_fact_to_find"]
    if left_out:
        print(f"\n{left_out} questions rest on no fact and were left out of the table.")
    print("\n" + json.dumps(result["chance"], indent=2))


if __name__ == "__main__":
    main()
