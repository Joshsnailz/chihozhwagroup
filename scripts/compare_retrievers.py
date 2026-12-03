"""Compare keyword, dense and fused search on the same questions, with no chat model.

For each retriever and each question, the top documents are checked against the answer
key in the knowledge base's manifest: whether they state every fact the answer needs
(coverage), and whether an out-of-date document stating an earlier value was ranked
among them (a trap).

    uv run python scripts/compare_retrievers.py --questions data/rewording-smoke/reworded.jsonl
"""

import argparse
import json
import time
from pathlib import Path

from chihozhwagroup.config import data_path
from chihozhwagroup.questions import DocumentIndex
from chihozhwagroup.retrieval import RETRIEVERS, make_retriever


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def measure(retriever, questions: list[dict], relevance: DocumentIndex, depths: list[int]) -> dict:
    started = time.perf_counter()
    ranked = {
        q["id"]: [hit.path for hit in retriever.search(q["text"], max(depths))] for q in questions
    }
    seconds = time.perf_counter() - started
    result: dict = {
        "questions": len(questions),
        "ms_per_question": round(1000 * seconds / len(questions), 1),
    }
    for depth in depths:
        covered = found = trapped = with_trap = 0
        for question in questions:
            top = ranked[question["id"]][:depth]
            relevant = relevance.relevant(question["needs"])
            needs = set().union(*(relevant.get(path, set()) for path in top))
            covered += len(needs) == len(question["needs"])
            found += any(path in relevant for path in top)
            if question["traps"]:
                traps = relevance.relevant(
                    [trap | {"item": None, "announced": False} for trap in question["traps"]]
                )
                with_trap += 1
                trapped += any(path in traps for path in top)
        result[f"coverage_at_{depth}"] = round(covered / len(questions), 4)
        result[f"any_relevant_at_{depth}"] = round(found / len(questions), 4)
        result[f"trap_at_{depth}"] = round(trapped / with_trap, 4) if with_trap else None
        result["questions_with_a_trap"] = with_trap
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--questions", type=data_path, required=True)
    parser.add_argument("--depths", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    questions = [q for q in rows(args.questions) if q["needs"]]
    manifest = rows(args.kb / "manifest.jsonl")
    relevance = DocumentIndex([record | {"doc_id": record["path"]} for record in manifest])
    result = {
        name: measure(make_retriever(name, args.kb), questions, relevance, args.depths)
        for name in RETRIEVERS
    }
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
