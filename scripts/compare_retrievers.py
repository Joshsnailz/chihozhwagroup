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

With `--wording`, the questions are read as an answering run reads them: each in its
reworded form where one of the wording files has it, and as generated otherwise. So a
search can be measured on the questions the answering runs ask, at any depth:

    uv run python scripts/compare_retrievers.py --questions data/questions/generation.jsonl --split development --expected answer --wording data/rewording-full/reworded.jsonl data/rewording-declines/reworded.jsonl --retrievers keyword --depths 5 10 20 50 100

Only questions that rest on a fact are measured, so the ones to decline are left out.
Some requests to be handed over rest on a fact too, and `--expected answer` leaves
those out, which gives the questions a run's summary counts as answerable. The result
says how many were asked in each wording.

`--wording` needs `--split`. The file an answering run reads holds the held-out
questions with the development ones, so which of the two is measured is always asked
for by name and never the outcome of leaving an option out.

Each depth is the best of one search made at the deepest depth. Documents that score
the same come in no promised order, so the best five of a deeper search are not always
the five a search for five gives, and a figure here can differ a little from the one an
answering run's rows give. The result says so where it is read: `measured_on` holds
the depth the one search was made to, and a note that a shallower figure is cut from
it.

Each share is given with its count beside it, under the same name ending `_counted`:
`count` of `of` questions. The count of a trap is out of the questions that have one.
`measured_on` holds a `read_with` list of what the figures rest on and do not show:
that a question a wording file rewords is measured in its reworded form and carries
that rewording's known error, and what `ms_per_question` holds. That last note is
written from the searches that were made: keyword search calls no model, dense and
fused search send every question to the embedding model and wait for its answer, and a
reranked search has the reranker read every pair, and each of those is in the time of
the search that does it. For none of them is it the wait of a customer.

`--out` writes the result with what it was measured on: the files' hashes, the options,
each reranker folder's hash and the commit. `measured_with` holds the options as given,
the versions of the libraries, and for each search how many entries its index holds and
what it ranks with: the settings of the keyword ranking; for dense search the embedding
model and how many documents were cut before they were embedded; for fused search
those and how the two lists are fused.

The file is not written over an earlier one, and with `--out` this code has to be at a
commit with nothing changed, so the result can be measured again.
"""

import argparse
import importlib.metadata
import json
import platform
import random
import time
from collections import Counter
from pathlib import Path

from chihozhwagroup.baseline import built_with, load_questions, wording_inputs
from chihozhwagroup.config import Settings, data_path
from chihozhwagroup.provenance import commit, file_hash, kb_inputs
from chihozhwagroup.questions import DocumentIndex
from chihozhwagroup.retrieval import (
    EMBEDDING_CTX,
    FUSION_CONSTANT,
    MAX_EMBEDDED_CHARS,
    RERANK_DEPTH,
    RETRIEVERS,
    DenseIndex,
    HybridIndex,
    KeywordIndex,
    make_retriever,
)

# What reads the documents, ranks them and reranks them.
LIBRARIES = ("bm25s", "PyStemmer", "numpy", "pdfplumber", "onnxruntime", "tokenizers")
CUT_FROM_ONE_SEARCH = (
    "Each search was made once, to `searched_to_depth`, the deepest of `depths`. The figure "
    "at a shallower depth is the best of that one search, cut to the depth. Documents that "
    "score the same come in no promised order, so the best five of a deeper search are not "
    "always the five a search for five gives: a shallower figure can differ a little from "
    "the one a search made to that depth gives, and from an answering run's rows."
)
READ_WITH = (
    (
        "Each share has its count beside it under the same name ending `_counted`: "
        "`count` of `of` questions. `trap_at_N` is out of the questions that have a trap, "
        "and is not given where there is none."
    ),
    (
        "The questions are measured in the wording the files give them. Where a wording "
        "file gives a question a machine-reworded form, that form is the one searched "
        "with, and it carries that rewording's known error: some rewordings ask something "
        "else than the question the answer key was built for, and coverage is still "
        "counted against that key. `of_each_wording`, where it is given, says how many "
        "questions were asked in each wording."
    ),
)
TIMED = (
    "`ms_per_question` is the time a search took as this process measured it, the "
    "questions one after another, with whatever else the machine was doing, and the "
    "first question may carry the cost of loading. It is not the wait of a customer: no "
    "chat model is called and no reply is written. What the time holds differs by search."
)


def timed(indexes: dict[str, dict]) -> str:
    """What `ms_per_question` holds for each search made, by what the search ranks with.

    `indexes` is what `index_of` gives for each search, under the search's name.
    """
    embedded = {
        name: told["embedding"]["model"] for name, told in indexes.items() if "embedding" in told
    }
    reranked = [name for name, told in indexes.items() if "reranker_source" in told]
    plain = [name for name in indexes if name not in embedded and name not in reranked]
    said = [TIMED]
    if plain:
        said.append(f"No model is called by: {'; '.join(plain)}.")
    if embedded:
        models = "; ".join(f"{name} ({model})" for name, model in embedded.items())
        said.append(
            "Every question is sent to the embedding model and its answer waited for, a "
            f"request to the model's server, and that wait is in the time of: {models}."
        )
    if reranked:
        said.append(
            "A reranker reads every pair of question and document in this process, after "
            f"the first search, and that is in the time of: {'; '.join(reranked)}."
        )
    return " ".join(said)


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
        result[f"coverage_at_{depth}_counted"] = counted(covered, len(questions))
        if by_section:
            name = f"coverage_at_{depth}_from_whole_documents"
            result[name] = round(surely / len(questions), 4)
            result[f"{name}_counted"] = counted(surely, len(questions))
            result[f"questions_with_a_section_at_{depth}"] = with_section
        result[f"any_relevant_at_{depth}"] = round(found / len(questions), 4)
        result[f"any_relevant_at_{depth}_counted"] = counted(found, len(questions))
        result[f"trap_at_{depth}"] = round(trapped / with_trap, 4) if with_trap else None
        result[f"trap_at_{depth}_counted"] = counted(trapped, with_trap)
        result["questions_with_a_trap"] = with_trap
    return result


def counted(count: int, of: int) -> dict[str, int]:
    """The count a share was worked out from, and how many questions it is out of."""
    return {"count": int(count), "of": of}


def chosen(
    questions: list[dict],
    split: str | None,
    keys_left_out: set[str],
    sample: int,
    seed: int,
    expected: str | None = None,
) -> list[dict]:
    """The questions measured: those that rest on a fact, of one split where asked, without
    the answer keys left out, of one expected action where asked, and a drawn sample of
    them where a size is given."""
    kept = [
        q
        for q in questions
        if q["needs"]
        and (not split or q["split"] == split)
        and q["key"] not in keys_left_out
        and (not expected or q.get("expected") == expected)
    ]
    if sample and sample < len(kept):
        kept = random.Random(seed).sample(sorted(kept, key=lambda q: q["id"]), sample)
    return kept


def measured_on(args: argparse.Namespace, questions: list[dict], indexes: dict[str, dict]) -> dict:
    """What a result was measured on, so that it can be made again and is not read as more.

    `indexes` is each search's index as `index_of` gives it: the note on the time a
    search took says what that search calls.
    """
    told = {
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
        "searched_to_depth": max(args.depths),
        "shallower_depths": CUT_FROM_ONE_SEARCH,
        "read_with": [*READ_WITH, timed(indexes)],
        "rerank_depth": args.rerank_depth if args.rerank else None,
        "rerankers": {folder.name: file_hash(folder) for folder in args.rerank},
    }
    if args.expected:
        told["expected"] = args.expected
    if args.wording:
        # The wording files under the names an answering run's record gives them.
        files = wording_inputs(args.wording)
        told["wording_files"] = {name: file_hash(path) for name, path in files.items()}
        told["of_each_wording"] = dict(sorted(Counter(q["wording"] for q in questions).items()))
    return told


def as_given(path: Path) -> str:
    """A path as a command writes it: `data/...` where it is in the data folder."""
    try:
        return (Path("data") / path.relative_to(Settings().data_dir.expanduser())).as_posix()
    except ValueError:
        return str(path)


def index_of(retriever) -> dict:
    """How much a search looks through, and what it ranks with."""
    first = getattr(retriever, "first", retriever)
    # Fused search holds a keyword index and a dense one. Dense search ranks by no
    # keyword at all, and keyword search by no embedding.
    fused = first if isinstance(first, HybridIndex) else None
    keywords = fused.keywords if fused else first if isinstance(first, KeywordIndex) else None
    dense = fused.dense if fused else first if isinstance(first, DenseIndex) else None
    paths = (keywords or dense or first).paths
    told: dict = {"index_entries": len(paths), "documents": len(set(paths))}
    if keywords:
        told["bm25"] = keywords.settings()
    if dense:
        told["embedding"] = {
            "model": dense.embedder.model,
            "context": EMBEDDING_CTX,
            "documents_cut_before_embedding": dense.cut_short,
            "cut_to_characters": MAX_EMBEDDED_CHARS,
            # The embeddings may be read from a file saved by an earlier search.
            "not_recorded": "the embedding model's digest, and the hash of the saved embeddings",
        }
    if fused:
        # Each list gives its best `depth`, and a document scores 1 / (constant + rank).
        told["fusion"] = {
            "method": "reciprocal rank fusion",
            "constant": FUSION_CONSTANT,
            "depth": fused.depth,
        }
    return told | built_with(retriever)


def measured_with(args: argparse.Namespace, indexes: dict[str, dict]) -> dict:
    """The options as given, each search's index, and the libraries, for the record."""
    return {
        "options": {
            "kb": as_given(args.kb),
            "questions": as_given(args.questions),
            "wording": [as_given(path) for path in args.wording or []],
            "split": args.split,
            "expected": args.expected,
            "not_in": as_given(args.not_in) if args.not_in else None,
            "retrievers": args.retrievers,
            "sections": args.sections,
            "rerank": [as_given(folder) for folder in args.rerank],
            # The option has a value of its own when no reranker is given, and it is not used.
            "rerank_depth": args.rerank_depth if args.rerank else None,
            "depths": args.depths,
            "sample": args.sample,
            "seed": args.seed,
        },
        "indexes": indexes,
        "worked_out_with": {"python": platform.python_version()}
        | {name: importlib.metadata.version(name) for name in LIBRARIES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--questions", type=data_path, required=True)
    parser.add_argument(
        "--wording",
        type=data_path,
        nargs="+",
        help="reworded.jsonl files, applied to the questions as an answering run applies them",
    )
    parser.add_argument("--depths", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--retrievers", nargs="+", choices=RETRIEVERS, default=list(RETRIEVERS))
    parser.add_argument("--rerank", type=data_path, nargs="+", default=[], help="reranker folders")
    parser.add_argument("--rerank-depth", type=int, default=RERANK_DEPTH)
    parser.add_argument("--sections", action="store_true", help="also keyword search by section")
    parser.add_argument("--split", choices=("development", "held_out"))
    parser.add_argument(
        "--expected",
        choices=("answer", "hand_off"),
        help="only the questions the answer key says to answer, or to hand over",
    )
    parser.add_argument("--not-in", type=data_path, help="leave out answer keys this file has")
    parser.add_argument("--sample", type=int, default=0, help="this many, drawn with --seed")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    if args.out:
        if args.out.exists():
            raise SystemExit(f"{args.out} is already there, and is not written over.")
        at = commit()
        if not at or at.endswith("-changed"):
            raise SystemExit(
                "This code is not at a commit with nothing changed, so the result could not "
                "be measured again."
            )
    if args.wording and not args.split:
        raise SystemExit(
            "With --wording, give --split: the file holds the held-out questions too, and "
            "which split is measured is asked for by name."
        )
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
        # With wording files the questions are read by the answering runs' own reader.
        load_questions(args.questions, None, args.wording, args.split)
        if args.wording
        else rows(args.questions),
        args.split,
        {q["key"] for q in rows(args.not_in)} if args.not_in else set(),
        args.sample,
        args.seed,
        args.expected,
    )
    if not questions:
        raise SystemExit("No question is left to measure.")
    manifest = rows(args.kb / "manifest.jsonl")
    relevance = DocumentIndex([record | {"doc_id": record["path"]} for record in manifest])
    result: dict[str, dict] = {}
    indexes: dict[str, dict] = {}
    for name in args.retrievers:
        search = make_retriever(name, args.kb)
        result[name] = measure(search, questions, relevance, args.depths)
        indexes[name] = index_of(search)
    if args.sections:
        cut = make_retriever("keyword", args.kb, by_section=True)
        result["keyword, by section"] = measure(cut, questions, relevance, args.depths) | {
            "documents_cut_into_sections": cut.documents_cut
        }
        indexes["keyword, by section"] = index_of(cut)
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
        indexes[name] = index_of(reranked)
    measured = {
        "measured_on": measured_on(args, questions, indexes),
        "searches": result,
        "measured_with": measured_with(args, indexes),
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(measured, indent=2))


if __name__ == "__main__":
    main()
