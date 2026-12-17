"""The answering questions put to the support app's agent, one question a chat.

The baseline (`baseline.py`) retrieves five documents for a question and asks the model
once. This asks the same questions of the agent the app serves
(`conversation.Assistant`, built as the server builds it by `assembly.assemble`): each
question is the first and only message of a new chat, and the agent decides for itself
whether to search, with what words and how often, before it replies, declines or hands
over.

The rows are scored by the same rule (`scoring.score`) and hold what a baseline run's
rows hold, so a run of this pairs with a saved baseline run question by question
(`scripts/compare_runs.py`), given the same question file, subset, split and wording
files:

    uv run python -m chihozhwagroup.answering --split development \
        --wording data/rewording-full/reworded.jsonl data/rewording-declines/reworded.jsonl \
        --out data/runs/agent-development

What the agent did is mapped onto the rule's three actions: a reply is an answer, a
decline a decline, a hand-over a hand_off. A turn that ended another way keeps its own
name as its action and is never the right action: the identity check was started
(`asked_for_identity`), the step limit was reached (`gave_up`), the chat no longer fitted
the context (`out_of_room`), or the model or the customer API failed (`error`). The last
three are counted as failures.

What differs from a baseline row, and is to be read with any comparison:

- `retrieved` is every page the agent was shown, over all its searches, in the order
  first shown, and the facts-retrieved measures are on those. The first search alone is
  measured beside them (`all_needs_retrieved_by_the_first_search`). A question the
  agent did not search for was shown nothing.
- `wait_for_reply_s` is the customer's wait: from the question to the first word of the
  reply they are shown, with every search and every earlier step of the model in it.
  Since the reply checks were added (after `1920455`) a reply is shown only once the whole
  of it has been written and checked, so this is the wait for the whole reply; in a run
  made at `1920455` it was the wait for the reply's first streamed word. Waits from the
  two are different measures under one name and are not compared. A
  baseline row has no such key; its wait is its `search_s` and `first_token_s` together.
- `first_token_s` means what it means in a baseline row, the first token of a chat
  request timed from that request: here the request that wrote the reply, the last of
  the question's several. It is not the customer's wait, and a row whose reply the code
  wrote (a question of the identity check, what a hand-over came to) has none.
- `search_seconds` is the time spent searching, over all the question's searches.
- `prompt_tokens` is the largest prompt of the question's model calls, and
  `output_tokens`, `done_reason` and `raw` are of the step that ended the turn.

The run changes nothing in the world: a question gives no identity details, so no chat
passes the identity check, and before it has passed the agent sends no tool call to the
customer API and records a hand-over itself. So the run reads the database it is given,
the app's by default, and makes no copy of it. As when the server starts, the database
is first brought to the current schema if it is behind.

The run can be stopped and started again: it goes on after the last question it
finished. `--rescore` scores the saved replies again with no model.

`--limit N` is for a trial. It asks the first N questions that are not blind-labelled
(the `gold_blind` subset), so that a trial writes no reply to a question whose label is
still to be made blind into a run folder; the record and the summary say so. Asked for
by name (`--subset gold_blind`), the blind-labelled questions are the ones it takes. A
run with no limit asks every question of its subset and split.
"""

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from chihozhwagroup import harness, provenance
from chihozhwagroup.assembly import Assembled, assemble, document_hashes
from chihozhwagroup.baseline import (
    load_questions,
    percentile_95,
    rate,
    retrieval_measures,
    summarise,
    wording_inputs,
)
from chihozhwagroup.config import data_path, database_url
from chihozhwagroup.conversation import TurnResult
from chihozhwagroup.questions import DocumentIndex
from chihozhwagroup.retrieval import Hit, Retriever
from chihozhwagroup.scoring import score

# What the agent did, as the scoring rule names it.
ACTIONS = {"reply": "answer", "decline": "decline", "hand_off": "hand_off"}
# A reply the code wrote in place of an answer keeps the name of what the turn came to.
NOT_AN_ANSWER = ("asked_for_identity", "identity_check_ended", "asked_to_confirm")
PROMPT = "the support app's agent"
# What a summary of this run says it is, so that its timing is not read as a baseline's.
KIND_OF_RUN = "agent"
# The questions labelled blind. A trial leaves them out unless it is asked for them.
BLIND = "gold_blind"


class Recording:
    """The agent's search, with what each search found kept as the search gave it: the
    agent's own step keeps a page's path and score, and this keeps its section too."""

    def __init__(self, inner: Retriever) -> None:
        self.inner = inner
        self.found: list[list[Hit]] = []

    def search(self, query: str, k: int = 5) -> list[Hit]:
        hits = self.inner.search(query, k)
        self.found.append(list(hits))
        return hits


def action_of(result: TurnResult) -> str:
    """The turn's outcome as one of the rule's actions, or under its own name."""
    if result.action == "reply" and result.decision in NOT_AN_ANSWER:
        return result.decision
    return ACTIONS.get(result.action, result.action)


def searches_of(turn: dict[str, Any], found: list[list[Hit]]) -> list[dict[str, Any]]:
    """Every search of the turn: the words looked for, how long it took, and the pages it
    gave in order. A search with nothing to look for never reached the search."""
    made = [s for s in turn["steps"] if s["kind"] == "search" and s["status"] == "ok"]
    return [
        {
            "query": step["request"]["query"],
            "k": step["request"]["k"],
            "seconds": round(step["ms"] / 1000, 3),
            "documents": [
                {"rank": rank, "path": hit.path, "score": hit.score, "section": hit.section}
                for rank, hit in enumerate(hits, 1)
            ],
        }
        for step, hits in zip(made, found, strict=True)
    ]


def shown(searches: list[dict[str, Any]]) -> tuple[list[str], list[int]]:
    """Every page these searches showed, once each, in the order first shown, and the
    section of each (0 for a whole document)."""
    seen: dict[tuple[str, int], None] = {}
    for search in searches:
        for document in search["documents"]:
            seen.setdefault((document["path"], document["section"]))
    return [path for path, _ in seen], [section for _, section in seen]


def answer(built: Assembled, question: dict, relevance: DocumentIndex) -> dict:
    """Ask one question in a new chat and score what came of it. Nothing is retried."""
    assistant = built.assistant
    search = assistant.retriever
    recording = Recording(search)
    assistant.retriever = recording
    chat = assistant.new_chat()
    try:
        with chat.lock:
            result = assistant.turn(chat, question["text"], harness.no_events)
    finally:
        assistant.retriever = search
    # The pages' text is in the knowledge base; a row keeps which pages, in what order.
    turn = harness.turn_row(question["text"], result, texts=False)
    searches = searches_of(turn, recording.found)
    retrieved, sections = shown(searches)
    decisions = [s for s in turn["steps"] if s["kind"] == "model" and "decision" in s["response"]]
    last = decisions[-1]["response"] if decisions else {}
    action = action_of(result)
    waited = result.timings["first_token_ms"]
    # The first token of the request that wrote the reply, timed from that request.
    replied = last.get("first_token_ms") if turn["written_by"] == "model" else None
    row: dict[str, Any] = {
        "id": question["id"],
        "type": question["type"],
        "split": question["split"],
        "wording": question.get("wording", "template"),
        "text": question["text"],
        "retrieved": retrieved,
    }
    if any(sections):
        row["retrieved_sections"] = sections
    row |= {
        "retrieved_by_the_first_search": (
            [document["path"] for document in searches[0]["documents"]] if searches else []
        ),
        "searches": searches,
        "search_seconds": round(sum(search["seconds"] for search in searches), 3),
        "raw": last.get("content", ""),
        "prompt_tokens": harness.largest_prompt(turn["steps"]),
        "output_tokens": last.get("output_tokens"),
        "wait_for_reply_s": None if waited is None else round(waited / 1000, 3),
        # Not rounded: `scripts/repeat_agreement.py` takes rows with the same first-token
        # time in two folders for one execution copied, and rounded times meet by chance.
        "first_token_s": None if replied is None else replied / 1000,
        "total_s": round(result.timings["turn_ms"] / 1000, 3),
        "model_s": harness.model_seconds(turn["steps"]),
        "done_reason": last.get("done_reason"),
        "model_calls": len(harness.model_steps(turn["steps"])),
        "failure": result.action if result.action in harness.ENDED_BADLY else None,
        "reply": result.reply,
        "reply_written_by": turn["written_by"],
        "decision": result.decision,
        "flags": turn["flags"],
        "handed_to": result.handed_to,
    }
    row |= score(question, action, result.reply)
    row |= retrieval_measures(question, retrieved, relevance)
    first = retrieval_measures(question, row["retrieved_by_the_first_search"], relevance)
    row |= {f"{name}_by_the_first_search": value for name, value in first.items()}
    return row | {"steps": turn["steps"]}


def tally(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items()))


def summarise_agent(rows: list[dict]) -> dict:
    """The baseline's summary of the same rows, and beside it what only this agent has:
    how the turns ended, how often it searched, and what its first search found."""

    def more(group: list[dict]) -> dict:
        answerable = [r for r in group if r["expected"] == "answer"]
        waited = [r["wait_for_reply_s"] for r in group if r.get("wait_for_reply_s") is not None]
        searched = [r["search_seconds"] for r in group if r["searches"]]
        return {
            # What each turn came to, the three actions of the rule and every other end.
            "actions": tally(r["action"] for r in group),
            "ended_another_way": sum(1 for r in group if r["action"] not in ACTIONS.values()),
            "replies_written_by_code": sum(1 for r in group if r["reply_written_by"] == "code"),
            "searched": sum(1 for r in group if r["searches"]),
            "searches_a_question": tally(len(r["searches"]) for r in group),
            "all_needs_retrieved_by_the_first_search": rate(
                [r.get("all_needs_retrieved_by_the_first_search") for r in answerable]
            ),
            "median_model_calls": statistics.median(r["model_calls"] for r in group),
            "most_model_calls": max(r["model_calls"] for r in group),
            "median_search_s": round(statistics.median(searched), 3) if searched else None,
            "p95_search_s": percentile_95(searched, 3),
            # The customer's wait, with every search and earlier step of the model in it.
            # The first-token figures beside it are of the one request that wrote the reply.
            "median_wait_for_reply_s": round(statistics.median(waited), 2) if waited else None,
            "p95_wait_for_reply_s": percentile_95(waited),
            "median_total_s": round(statistics.median(r["total_s"] for r in group), 2),
            "p95_total_s": percentile_95([r["total_s"] for r in group]),
        }

    by_group: dict[str, list[dict]] = {"all": rows}
    for row in rows:
        by_group.setdefault(f"expected:{row['expected']}", []).append(row)
        by_group.setdefault(f"type:{row['type']}", []).append(row)
        by_group.setdefault(f"wording:{row['wording']}", []).append(row)
    return {name: counted | more(by_group[name]) for name, counted in summarise(rows).items()}


READ_WITH = {
    "agent": (
        "The agent the support app serves (conversation.Assistant), built as the server "
        "builds it. Each question is the only message of a new chat."
    ),
    "actions": (
        "A reply is scored as an answer, a decline as a decline, a hand-over as a hand_off. "
        "A turn that ended another way keeps its own name (asked_for_identity, "
        "identity_check_ended, asked_to_confirm, gave_up, out_of_room, error), is never the "
        "right action and is never left out; gave_up, out_of_room and error are the failures."
    ),
    "facts_retrieved": (
        "Measured on every page the agent was shown over all its searches; "
        "all_needs_retrieved_by_the_first_search is the first search alone. The agent "
        "chooses the words it searches with, and whether to search: a question it did not "
        "search for was shown nothing."
    ),
    "wait": (
        "The customer's wait is wait_for_reply_s: from the question to the first word of "
        "the reply they are shown, with every search and every earlier step of the model in "
        "it. After 1920455 a reply is shown only once all of it is written and checked, so "
        "this is the wait for the whole reply; at 1920455 it was the wait for the first "
        "streamed word, and the two are not compared. It is set beside a baseline run's "
        "search and first token, never beside its first token. first_token_s here is the "
        "first token of the one model request that wrote the reply, timed from that request, and only where the model wrote the "
        "reply: it is not a wait."
    ),
    "one_run": "One run with one seed at temperature 0.",
    "not_a_first_look": (
        "This agent was designed after the earlier answering runs on these question sets, "
        "development and held-out, had been scored and reported, so a run of it on either "
        "split is not a first look."
    ),
}


def trial_note(settings: dict[str, Any]) -> dict[str, str]:
    """What a summary says of a run that was limited to its first questions."""
    if not settings.get("limit"):
        return {}
    if settings.get("limit_leaves_out"):
        which = f"that are not blind-labelled ({settings['limit_leaves_out']})"
    else:
        which = "of the subset asked for"
    return {
        "trial": f"A trial: the first {settings['limit']} questions {which}, not the "
        "whole of the split. Its figures are not a result."
    }


def first_questions(questions: list[dict], limit: int, subset: str | None) -> list[dict]:
    """The questions of a trial: the first `limit`, leaving out the blind-labelled ones
    unless they are the subset that was asked for."""
    if subset != BLIND:
        questions = [q for q in questions if BLIND not in q.get("subsets", [])]
    return questions[:limit]


def write_summary(out: Path, rows: list[dict], made: dict) -> dict:
    settings = made["settings"]
    named = ("model", "num_ctx", "top_k", "thinking", "reranker", "rerank_depth", "max_steps")
    summary = (
        {key: settings[key] for key in named if key in settings}
        | {"retriever": settings["retriever"], "prompt": PROMPT, "kind_of_run": KIND_OF_RUN}
        | {"produced_by": made, "read_with": READ_WITH | trial_note(settings)}
        | summarise_agent(rows)
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def relevance_of(kb: Path, url: str) -> DocumentIndex:
    """Which documents state which facts, from the knowledge base's manifest. The folder
    has to be the knowledge base the database holds, since the agent searches the
    database and the manifest is what its pages are scored by."""
    lines = (kb / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    manifest = [json.loads(line) for line in lines]
    if {record["path"]: record["sha256"] for record in manifest} != document_hashes(url):
        raise SystemExit(
            f"The documents in {kb} are not the ones the database holds, so the pages the "
            "agent finds cannot be scored by this folder's manifest."
        )
    return DocumentIndex([record | {"doc_id": record["path"]} for record in manifest])


def run(args: argparse.Namespace) -> dict:
    questions = load_questions(args.questions, args.subset, args.wording, args.split)
    if args.limit:
        questions = first_questions(questions, args.limit, args.subset)
    if args.rerank and not args.rerank.is_dir():
        raise SystemExit(f"{args.rerank} is not a folder, so there is no reranker to load.")
    url = args.database_url or database_url()
    # The answer key is opened only to score what was retrieved, never to search.
    relevance = relevance_of(args.kb, url)
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / "results.jsonl"
    done = {row["id"] for row in harness.rows(results)} if results.exists() else set()
    built = assemble(url, args.facts, args.model, args.base_url, args.rerank)
    client = built.assistant.client
    try:
        made = harness.record(
            args.out,
            built,
            args=args,
            url=url,
            cloned_from=None,
            inputs={"questions": args.questions}
            | provenance.kb_inputs(args.kb)
            | wording_inputs(args.wording),
            rows_already=len(done),
            settings={
                "prompt": PROMPT,
                "subset": args.subset,
                "split": args.split,
                "limit": args.limit,
                # A trial leaves the blind-labelled questions out unless asked for them.
                "limit_leaves_out": BLIND if args.limit and args.subset != BLIND else None,
            },
        )
        with results.open("a", encoding="utf-8") as handle:
            for position, question in enumerate(questions, 1):
                if question["id"] in done:
                    continue
                row = answer(built, question, relevance)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"{position}/{len(questions)} {row['correct']!s:5} [{row['type']}]",
                    flush=True,
                )
    finally:
        client.close()
    return write_summary(args.out, harness.rows(results), made)


def rescore(args: argparse.Namespace) -> dict:
    """Score the saved replies again, after a change to the scoring rules. No model is
    called. The answer key is the question file the run was made from: another file stops
    it, and so does a folder with no record of what it was made from."""
    if not (args.out / "run.json").exists():
        raise SystemExit(
            f"{args.out} has no run.json, so the question file and settings it was made "
            "with are not known, and its replies cannot be scored again against them."
        )
    provenance.same_input(args.out, "questions", args.questions)
    by_id = {q["id"]: q for q in load_questions(args.questions, None, None)}
    results = args.out / "results.jsonl"
    rows = [
        row | score(by_id[row["id"]], row["action"], row.get("reply", ""))
        for row in harness.rows(results)
    ]
    provenance.replace_rows(results, rows)
    made = provenance.mark_rescored(args.out)
    assert made is not None
    return write_summary(args.out, rows, made)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--database-url",
        help="the database the agent reads; by default the app's own, CHIHOZHWA_DATABASE_URL",
    )
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--kb", type=data_path, default="data/kb", help="for its manifest")
    parser.add_argument("--rerank", type=data_path, default="data/models/ms-marco-MiniLM-L6-v2")
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--subset", help="smoke, nightly, gold or gold_blind")
    parser.add_argument("--split", choices=("development", "held_out"), required=True)
    parser.add_argument(
        "--wording",
        type=data_path,
        nargs="+",
        help="one or more reworded.jsonl files from chihozhwagroup.rewording",
    )
    parser.add_argument("--out", type=data_path, required=True)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="a trial: ask only the first N questions that are not blind-labelled "
        "(gold_blind), unless --subset gold_blind asks for those",
    )
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--rescore", action="store_true", help="score saved replies again")
    args = parser.parse_args()
    print(json.dumps((rescore if args.rescore else run)(args), indent=2))


if __name__ == "__main__":
    main()
