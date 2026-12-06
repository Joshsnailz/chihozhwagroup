"""Compare keyword, dense and fused search, and rerankers, on the same questions. No chat model.

For each retriever and each question, the top documents are checked against the answer
key in the knowledge base's manifest: whether they state every fact the answer needs
(coverage), and whether an out-of-date document stating an earlier value was ranked
among them (a trap).

    uv run python scripts/compare_retrievers.py --questions data/rewording-smoke/reworded.jsonl

With `--sections`, keyword search over the sections of the documents that have them is
measured too. The answer key says what a document states and not which section states
it, so a section is credited with all of it (an upper bound), and the same measure is
given with whole documents alone counted (the lower one).

The by-section measures of any relevant document and of a trap rest on that upper bound
too.

With `--rerank`, each folder given is a reranker put over keyword search, and its row
says how many of the pairs it read were cut to fit it. Every reranker is given pairs of
at most `RERANKER_TOKENS` tokens, whatever more its model could read, so one that reads
longer text is not measured at its best. A reranker is chosen on development questions
only, so `--rerank` needs `--split development`.

To pick one on questions the answering runs are not scored on, `--not-in
data/questions/generation.jsonl` keeps the questions whose answer key no generation
question has:

    uv run python scripts/compare_retrievers.py --questions data/rewording-full/reworded.jsonl --split development --not-in data/questions/generation.jsonl --retrievers keyword --rerank data/models/ms-marco-MiniLM-L6-v2 --depths 5

Those questions are apart from the generation set by answer key, not by fact: most rest
on a fact some generation question also rests on, and their mix of kinds is not the
generation set's (more computed and compared answers, fewer lookups). The result says
how many of each kind were measured.

`--out` writes the result with what it was measured on: the files' hashes, the options,
each reranker folder's hash and the commit.
"""

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash, kb_inputs
from chihozhwagroup.questions import DocumentIndex
from chihozhwagroup.retrieval import RERANK_DEPTH, RETRIEVERS, make_retriever


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def measure(retriever, questions: list[dict], relevance: DocumentIndex, depths: list[int]) -> dict:
    started = time.perf_counter()
    hits = {q["id"]: retriever.search(q["text"], max(depths)) for q in questions}
    seconds = time.perf_counter() - started
    ranked = {i: [hit.path for hit in found] for i, found in hits.items()}
    # A section is credited with what its whole document states, which may be more than
    # it holds. Where sections were found, the whole documents are also counted alone.
    by_section = any(hit.section for found in hits.values() for hit in found)
    result: dict = {
        "questions": len(questions),
        "ms_per_question": round(1000 * seconds / len(questions), 1),
    }
    for depth in depths:
        covered = surely = with_section = found = trapped = with_trap = 0
        for question in questions:
            top = ranked[question["id"]][:depth]
            relevant = relevance.relevant(question["needs"])
            needs = set().union(*(relevant.get(path, set()) for path in top))
            covered += len(needs) == len(question["needs"])
            whole = [hit.path for hit in hits[question["id"]][:depth] if not hit.section]
            with_section += len(whole) < len(top)
            from_whole = set().union(*(relevant.get(path, set()) for path in whole))
            surely += len(from_whole) == len(question["needs"])
            found += any(path in relevant for path in top)
            if question["traps"]:
                traps = relevance.relevant(
                    [trap | {"item": None, "announced": False} for trap in question["traps"]]
                )
                with_trap += 1
                trapped += any(path in traps for path in top)
        result[f"coverage_at_{depth}"] = round(covered / len(questions), 4)
        if by_section:
            result[f"coverage_at_{depth}_from_whole_documents"] = round(surely / len(questions), 4)
            result[f"questions_with_a_section_at_{depth}"] = with_section
        result[f"any_relevant_at_{depth}"] = round(found / len(questions), 4)
        result[f"trap_at_{depth}"] = round(trapped / with_trap, 4) if with_trap else None
        result["questions_with_a_trap"] = with_trap
    return result


def chosen(
    questions: list[dict], split: str | None, keys_left_out: set[str], sample: int, seed: int
) -> list[dict]:
    """The questions measured: those that rest on a fact, of one split where asked, without
    the answer keys left out, and a drawn sample of them where a size is given."""
    kept = [
        q
        for q in questions
        if q["needs"] and (not split or q["split"] == split) and q["key"] not in keys_left_out
    ]
    if sample and sample < len(kept):
        kept = random.Random(seed).sample(sorted(kept, key=lambda q: q["id"]), sample)
    return kept


def measured_on(args: argparse.Namespace, questions: list[dict]) -> dict:
    """What a result was measured on, so that it can be made again and is not read as more."""
    return {
        "commit": commit(),
        "questions": file_hash(args.questions),
        "knowledge_base": {name: file_hash(path) for name, path in kb_inputs(args.kb).items()},
        "split": args.split,
        "answer_keys_left_out_from": file_hash(args.not_in) if args.not_in else None,
        "sample": args.sample,
        "seed": args.seed,
        "questions_measured": len(questions),
        "of_each_kind": dict(sorted(Counter(q["type"] for q in questions).items())),
        "depths": args.depths,
        "rerank_depth": args.rerank_depth if args.rerank else None,
        "rerankers": {folder.name: file_hash(folder) for folder in args.rerank},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--questions", type=data_path, required=True)
    parser.add_argument("--depths", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--retrievers", nargs="+", choices=RETRIEVERS, default=list(RETRIEVERS))
    parser.add_argument("--rerank", type=data_path, nargs="+", default=[], help="reranker folders")
    parser.add_argument("--rerank-depth", type=int, default=RERANK_DEPTH)
    parser.add_argument("--sections", action="store_true", help="also keyword search by section")
    parser.add_argument("--split", choices=("development", "held_out"))
    parser.add_argument("--not-in", type=data_path, help="leave out answer keys this file has")
    parser.add_argument("--sample", type=int, default=0, help="this many, drawn with --seed")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    if args.rerank and args.split != "development":
        raise SystemExit(
            "A reranker is chosen on development questions only: give --split development."
        )
    if args.rerank and args.rerank_depth < max(args.depths):
        raise SystemExit(
            f"--rerank-depth {args.rerank_depth} is below the deepest of --depths "
            f"({max(args.depths)}): more would be reranked than the result says."
        )
    questions = chosen(
        rows(args.questions),
        args.split,
        {q["key"] for q in rows(args.not_in)} if args.not_in else set(),
        args.sample,
        args.seed,
    )
    manifest = rows(args.kb / "manifest.jsonl")
    relevance = DocumentIndex([record | {"doc_id": record["path"]} for record in manifest])
    result = {
        name: measure(make_retriever(name, args.kb), questions, relevance, args.depths)
        for name in args.retrievers
    }
    if args.sections:
        cut = make_retriever("keyword", args.kb, by_section=True)
        result["keyword, by section"] = measure(cut, questions, relevance, args.depths) | {
            "documents_cut_into_sections": cut.documents_cut
        }
    for folder in args.rerank:
        reranked = make_retriever(
            "keyword", args.kb, reranker=folder, rerank_depth=args.rerank_depth
        )
        name = f"keyword, best {args.rerank_depth} reranked by {folder.name}"
        result[name] = measure(reranked, questions, relevance, args.depths) | {
            "pairs_read": reranked.reranker.pairs,
            "pairs_cut_to_fit": reranked.reranker.cut,
            "questions_cut_to_fit": reranked.reranker.questions_cut,
        }
    measured = {"measured_on": measured_on(args, questions), "searches": result}
    if args.out:
        args.out.write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(measured, indent=2))


if __name__ == "__main__":
    main()
