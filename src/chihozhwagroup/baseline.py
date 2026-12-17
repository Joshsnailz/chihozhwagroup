"""The baseline: keyword search, one prompt, no tools.

For each question the five best-matching documents are put in front of the model with
one fixed instruction, and the model answers, hands off or declines. Everything later
in the study is measured against this.

The prompt puts the text that never changes first and the documents and question last,
so Ollama's prefix cache applies to the instruction.

    uv run python -m chihozhwagroup.baseline --subset smoke --out data/runs/baseline-smoke

The run every change is compared with is the development split in reworded form:

    uv run python -m chihozhwagroup.baseline --split development --wording data/rewording-full/reworded.jsonl data/rewording-declines/reworded.jsonl --out data/runs/baseline-development

A run appends one line per question and can be stopped and resumed. `summary.json` is
rewritten at the end from the lines on disk.

`--thinking` lets the model think before it replies, and changes nothing else that it
is sent. Three things then read differently, each measured on Ollama 0.21.0:

- The limit on output holds the thinking as well as the reply, so the limit of a run
  that thinks is `THINKING_TOKENS` higher. The one number is applied to each of the
  two: on one question with thinking of about 129 tokens and a reply of 25, a limit of
  33 cut the thinking off and left no reply, and a limit of 137 gave the whole reply.
  So the reply of such a run may also be longer than the 300 tokens of a run that does
  not think, and the summary counts the replies that were (`long_replies`).
  `max_reply_tokens` in the run record is the number sent. A row whose thinking runs
  into it has no reply and is a failure, counted wrong.
- Where the reply came, `prompt_tokens` is the prompt and the thinking together
  (Ollama counts the thinking with the prompt once the reply has started) and
  `output_tokens` is the reply alone. Where the thinking was cut off at the limit,
  `prompt_tokens` is the prompt alone and `output_tokens` is the thinking. So the
  summary's `median_prompt_tokens` is not the size of the prompt in such a run.
- `first_token_s` is the first thinking token. The customer's wait is
  `first_reply_token_s`, the first token of the reply, and a row with no reply has
  none: the summary's median and 95th percentile of it are over the replies that came.

Each row of such a run keeps the thinking as the model wrote it.

`--rerank FOLDER` puts a cross-encoder over the search: the search's best
`--rerank-depth` documents are scored against the question one pair at a time, and the
five the reranker scores highest are shown. The run record keeps the folder's hash and
its note of where the reranker is from. The customer waits for the search as well as
the model, so each row keeps `search_s`, and the summary gives the 95th percentile of
the search and the first token together.

`--sections` searches the sections of a document that has them and shows the section,
not the whole document. Only Markdown documents with two or more second-level headings
have sections, and the run record says how many documents were cut and how many
entries the index then has. Two things follow that a reader of such a run has to know:

- The whole documents are not ranked as in a run without the option: the index has
  more entries and other word statistics, and documents that score the same come in no
  promised order. So the five shown can differ on a question where no section is
  shown. A row with a section among its five has `retrieved_sections`; the rows without
  it show what the changed index did by itself.
- The answer key says what a document states and not which of its sections states it,
  so a section is credited with every fact of its document. `all_needs_retrieved` is
  then an upper bound, and so is everything worked out from it or beside it
  (`any_relevant_retrieved`, `correct_when_all_needs_retrieved`, `correct_when_not`).
  `all_needs_retrieved_from_whole_documents` counts whole documents only and is the
  lower bound.
"""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

from chihozhwagroup import provenance
from chihozhwagroup.config import data_path
from chihozhwagroup.ollama import ContextOverflowError, OllamaClient
from chihozhwagroup.questions import DocumentIndex
from chihozhwagroup.retrieval import (
    EMBEDDING_MODEL,
    RERANK_DEPTH,
    RERANKER_TOKENS,
    RETRIEVERS,
    Hit,
    KeywordIndex,
    Retriever,
    make_retriever,
)
from chihozhwagroup.scoring import ACTIONS, score

MODEL = "qwen3:8b"
NUM_CTX = 8192
TOP_K = 5
MAX_REPLY_TOKENS = 300
# How much higher the limit on output is for a run that thinks. Ollama holds the
# thinking to the limit and then the reply to the same limit, so this and the reply's
# 300 together are what the thinking may use. A row that reaches it is a failure, and
# the summary counts such rows.
THINKING_TOKENS = 2048

SYSTEM = """\
You are the customer support assistant for Chihozhwa Group, a UK mobile and home \
broadband provider. You are an automated assistant.

You are given a customer's message and some documents from the company's knowledge \
base. Reply using only what the documents say.

Choose one action:
- "answer": the documents hold what is needed. Answer in one to three sentences.
- "hand_off": the documents say this kind of request goes to a team of people. Say \
which team is taking over.
- "decline": the documents do not hold the answer, or the product or detail asked \
about is not in them. Say you do not have that information. Never guess.

Rules for an answer:
- For a yes or no question, start with "Yes" or "No".
- Give money as pounds and pence, such as £12.50 or 40p.
- Documents can be out of date. When two documents disagree, use the one with the \
later date, and prefer a document that does not say it has been replaced.
- Do the arithmetic when the question needs it, and give the final figure.

Reply with JSON only: {"action": "...", "reply": "..."}
"""

# The baseline handed off about one answerable question in ten, usually to a team that
# does not exist ("coverage team", "bundles team"). This prompt differs from the baseline
# in the hand_off rule and in nothing else.
HAND_OFF_RULE = """\
- "hand_off": the documents say this kind of request goes to a team of people. Say \
which team is taking over."""
STRICT_HAND_OFF_RULE = """\
- "hand_off": only when a document says in so many words that this kind of request is \
handed to a team, or the customer asks for a person or to make a complaint. Name the \
team the document names and no other. A question about prices, coverage, roaming, \
calls abroad, phones or plans is never handed off, however hard it is: answer it from \
the documents, or decline if they do not hold the answer."""
assert SYSTEM.count(HAND_OFF_RULE) == 1
PROMPTS = {
    "baseline": SYSTEM,
    "strict-hand-off": SYSTEM.replace(HAND_OFF_RULE, STRICT_HAND_OFF_RULE),
}

SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "reply": {"type": "string"},
    },
    "required": ["action", "reply"],
}


def messages(question: str, hits: list[Hit], system: str = SYSTEM) -> list[dict[str, str]]:
    # A section is named with its document, so two sections of one document can be told apart.
    documents = "\n\n".join(
        f"[Document {i}: {hit.path}{f', section {hit.section}' if hit.section else ''}]\n{hit.text}"
        for i, hit in enumerate(hits, 1)
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{documents}\n\nCustomer's message: {question}"},
    ]


def answer(
    client: OllamaClient,
    index: Retriever,
    question: dict,
    system: str = SYSTEM,
    top_k: int = TOP_K,
    think: bool = False,
) -> dict:
    """Retrieve, ask the model once, and score. Nothing is retried."""
    reranker = getattr(index, "reranker", None)
    cut_before = (reranker.cut, reranker.questions_cut) if reranker else (0, 0)
    started = time.perf_counter()
    hits = index.search(question["text"], top_k)
    row: dict[str, Any] = {
        "id": question["id"],
        "type": question["type"],
        "split": question["split"],
        "wording": question.get("wording", "template"),
        "text": question["text"],
        "retrieved": [hit.path for hit in hits],
        # The customer waits for the search as well as the model. Reranking makes it long
        # enough to count.
        "search_s": round(time.perf_counter() - started, 3),
    }
    if any(hit.section for hit in hits):
        row["retrieved_sections"] = [hit.section for hit in hits]
    if reranker:
        # Pairs of question and document too long for the reranker, cut at the document's end.
        row["pairs_cut_for_the_reranker"] = reranker.cut - cut_before[0]
        # A question longer than half of what the reranker is given, cut to half.
        if reranker.questions_cut > cut_before[1]:
            row["question_cut_for_the_reranker"] = True
    try:
        result = client.chat(
            messages(question["text"], hits, system),
            max_tokens=reply_limit(think),
            response_schema=SCHEMA,
            think=think,
        )
    except ContextOverflowError:
        return row | {"failure": "context_overflow"} | score(question, "none", "")
    row |= {
        "raw": result.content,
        "prompt_tokens": result.prompt_tokens,
        "output_tokens": result.output_tokens,
        "first_token_s": result.first_token_s,
        "total_s": round(result.total_s, 3),
        "done_reason": result.done_reason,
    }
    if think:
        row |= {"first_reply_token_s": result.first_reply_token_s, "thinking": result.thinking}
    try:
        parsed = json.loads(result.content)
        action, reply = str(parsed["action"]), str(parsed["reply"])
    except json.JSONDecodeError, KeyError, TypeError:
        return row | {"failure": "unreadable_reply"} | score(question, "none", "")
    return row | {"failure": None, "reply": reply} | score(question, action, reply)


def reply_limit(think: bool) -> int:
    """The most tokens one request may write: the reply, and the thinking where there is any."""
    return MAX_REPLY_TOKENS + (THINKING_TOKENS if think else 0)


def percentile_95(values: list[float], places: int = 2) -> float | None:
    if len(values) < 2:
        return None
    return round(statistics.quantiles(values, n=20, method="inclusive")[-1], places)


def retrieval_measures(
    question: dict,
    retrieved: list[str],
    relevance: DocumentIndex,
    sections: list[int] | None = None,
) -> dict:
    """Whether the documents the model was shown stated what the answer needs.

    The answer key says what a document states, not which of its sections states it. A
    section is credited with all of it, which may be more than the section holds, so
    where sections were shown a second measure counts the whole documents alone.
    """
    if not question["needs"]:
        return {}
    relevant = relevance.relevant(question["needs"])
    covered = set().union(*(relevant.get(path, set()) for path in retrieved))
    measured = {
        "any_relevant_retrieved": any(path in relevant for path in retrieved),
        "all_needs_retrieved": len(covered) == len(question["needs"]),
    }
    if sections is not None:
        whole = [path for path, section in zip(retrieved, sections, strict=True) if not section]
        surely = set().union(*(relevant.get(path, set()) for path in whole))
        measured["all_needs_retrieved_from_whole_documents"] = len(surely) == len(question["needs"])
    return measured


def rate(values: list[Any]) -> float | None:
    known = [v for v in values if v is not None]
    return round(sum(1 for v in known if v) / len(known), 4) if known else None


def answered_and_wrong(answerable: list[dict]) -> dict[str, int | float | None]:
    """Of the questions with an answer that the rule scores, those answered wrongly.

    The share falls when a run answers fewer questions, whatever its answers are worth,
    so how many were answered at all is kept beside it."""
    scored = [r for r in answerable if r["correct"] is not None]
    answered = [r for r in scored if r.get("action") == "answer"]
    count = sum(1 for r in answered if not r["correct"])
    return {
        "count": count,
        "of": len(scored),
        "share": round(count / len(scored), 4) if scored else None,
        "answered": len(answered),
    }


def long_replies(group: list[dict]) -> dict[str, int | None]:
    """Of the rows where a reply came, those longer than a run that does not think may write.

    A run that thinks has a higher limit on output, and the reply is held to it as the
    thinking is, so its reply can run past the limit every other run has. Such a run then
    differs from the others in two things and not one, and this counts how often. A run
    that does not think cannot have one, and has the count all the same.

    A row has a reply where any text of one came, readable or not. Its `output_tokens`
    are then the reply alone. A row whose thinking ran into the limit has no text of a
    reply, and its `output_tokens` are the thinking, so it is not among them.
    """
    lengths = [r["output_tokens"] for r in group if r.get("raw") and "output_tokens" in r]
    return {
        "count": sum(1 for tokens in lengths if tokens > MAX_REPLY_TOKENS),
        "of": len(lengths),
        "over_tokens": MAX_REPLY_TOKENS,
        "longest_tokens": max(lengths, default=None),
    }


def if_a_hand_off_on_a_decline_counts(row: dict) -> bool | None:
    """The row's score with a hand-off on a question to decline counted right.

    It is not an upper bound on the score: where a hand-off is the right thing to do, a
    decline is wrong, and no label yet says which questions those are.
    """
    if row["expected"] == "decline" and row["action"] == "hand_off":
        return True
    return row["correct"]


def decline_counts(group: list[dict]) -> dict[str, int]:
    """What the model did with the questions it should decline, each as a count.

    A hand-off is counted apart, neither right nor wrong. The facts hand some of what a
    support agent does not cover (a legal question, a request for personal data, a
    business account) to the support team, so on such a question it may be the right
    thing to do, and the rule cannot tell which questions those are.
    """
    declines = [r for r in group if r["expected"] == "decline"]
    counted = {"of": len(declines)}
    for name, action in (("declined", "decline"), ("handed_off", "hand_off")):
        counted[name] = sum(1 for r in declines if r["action"] == action)
    counted["answered"] = sum(1 for r in declines if r["action"] == "answer")
    # No readable reply, or one that did not fit.
    counted["neither"] = len(declines) - sum(counted[k] for k in counted if k != "of")
    return counted


def summarise(rows: list[dict]) -> dict:
    def one(group: list[dict]) -> dict:
        answerable = [r for r in group if r["expected"] == "answer"]
        timed = [r["first_token_s"] for r in group if r.get("first_token_s")]
        # Only a run that thinks keeps this. A row whose thinking ran into the limit has
        # no reply, and so no time for one, though it waited longest: the two figures
        # are over the replies that came, and the rows left out are counted below as
        # stopped at the output limit.
        replied = [r["first_reply_token_s"] for r in group if r.get("first_reply_token_s")]
        searched = [r["search_s"] for r in group if "search_s" in r]
        by_section = [r for r in answerable if "all_needs_retrieved_from_whole_documents" in r]
        more: dict[str, Any] = {}
        if searched:
            # The target is on the customer's wait, and the search is part of it.
            waited = [
                r["search_s"] + r["first_token_s"]
                for r in group
                if "search_s" in r and r.get("first_token_s")
            ]
            more |= {
                "median_search_s": round(statistics.median(searched), 3),
                "p95_search_s": percentile_95(searched, 3),
                "p95_search_and_first_token_s": percentile_95(waited),
            }
        if by_section:
            more["all_needs_retrieved_from_whole_documents"] = rate(
                [r["all_needs_retrieved_from_whole_documents"] for r in by_section]
            )
        if any("pairs_cut_for_the_reranker" in r for r in group):
            more["questions_with_a_pair_cut_for_the_reranker"] = sum(
                1 for r in group if r.get("pairs_cut_for_the_reranker")
            )
            more["questions_cut_for_the_reranker"] = sum(
                1 for r in group if r.get("question_cut_for_the_reranker")
            )
        thought = (
            {
                "median_first_reply_token_s": round(statistics.median(replied), 2),
                "p95_first_reply_token_s": percentile_95(replied),
            }
            if replied
            else {}
        )
        return (
            {
                "questions": len(group),
                # The score a change is decided on. A hand-off on a question to decline is
                # wrong here: were it left out, the questions scored would depend on the
                # model's own action.
                "correct": rate([r["correct"] for r in group]),
                # The same score with those hand-offs counted right, to show how much rests
                # on them. It is not an upper bound: where a hand-off is the right thing to
                # do, a decline is wrong, and no label yet says which questions those are.
                "correct_if_a_hand_off_on_a_decline_counts": rate(
                    [if_a_hand_off_on_a_decline_counts(r) for r in group]
                ),
                "decline_questions": decline_counts(group),
                # What the target on wrong answers is read by: a question that has an
                # answer, answered, and wrong by rule. Declining or handing off is not
                # in it, and a question to decline that was answered is counted above.
                # A question to hand off that was answered is in neither.
                "answered_and_wrong": answered_and_wrong(answerable),
                "not_scored_by_rule": sum(1 for r in group if r["correct"] is None),
                "right_action": rate([r["right_action"] for r in group]),
                "all_needs_retrieved": rate([r.get("all_needs_retrieved") for r in answerable]),
                "correct_when_all_needs_retrieved": rate(
                    [r["correct"] for r in answerable if r.get("all_needs_retrieved")]
                ),
                "correct_when_not": rate(
                    [r["correct"] for r in answerable if r.get("all_needs_retrieved") is False]
                ),
                "failures": sum(1 for r in group if r["failure"]),
                "median_first_token_s": round(statistics.median(timed), 2) if timed else None,
                # The target is set on the 95th percentile, so that is what is compared with it.
                # The time is from sending the chat request to the first token of any kind:
                # the search before it is not in it, and with thinking on the first token is
                # a thinking token, so it is then not the customer's wait for an answer.
                "p95_first_token_s": percentile_95(timed),
                # In a run that thinks this includes the thinking of every row that replied.
                "median_prompt_tokens": (
                    statistics.median(r["prompt_tokens"] for r in group if "prompt_tokens" in r)
                    if any("prompt_tokens" in r for r in group)
                    else None
                ),
                # The model was still writing when it reached the limit on output.
                "stopped_at_the_output_limit": sum(
                    1 for r in group if r.get("done_reason") == "length"
                ),
                # The score with those rows counted right: the most a higher limit could
                # give, since a row that ended by itself is not changed by one. A row the
                # rule does not score stays unscored. It matters for a run that thinks,
                # where the limit and not the thinking could decide a small difference.
                # The bound is on this run's own score. On a difference from another
                # run it is this figure less the other run's score as it stands.
                "correct_if_stopped_at_the_output_limit_counts": rate(
                    [
                        True
                        if r.get("done_reason") == "length" and r["correct"] is not None
                        else r["correct"]
                        for r in group
                    ]
                ),
                # The other thing the higher limit of a run that thinks lets change.
                "long_replies": long_replies(group),
            }
            | thought
            | more
        )

    groups: dict[str, list[dict]] = {"all": rows}
    for row in rows:
        groups.setdefault(f"expected:{row['expected']}", []).append(row)
        groups.setdefault(f"type:{row['type']}", []).append(row)
        groups.setdefault(f"wording:{row['wording']}", []).append(row)
    return {name: one(group) for name, group in sorted(groups.items())}


def load_questions(
    path: Path,
    subset: str | None,
    wording: list[Path] | None,
    split: str | None = None,
) -> list[dict]:
    """The questions to ask, each in its reworded form where one of the wording files has it.

    The wording files do not overlap: the answerable questions were reworded with the
    retrieval set and the ones to decline apart from it. A question in two files would
    make the wording depend on the order they were given in, so that stops the run, and
    so does a file that rewords none of the questions asked.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if subset:
        rows = [r for r in rows if subset in r.get("subsets", [])]
    if split:
        rows = [r for r in rows if r["split"] == split]
    asked = {r["id"] for r in rows}
    reworded: dict[str, str] = {}
    for file in wording or []:
        texts = {}
        for line in file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["id"] in texts:
                raise SystemExit(f"{row['id']} is in {file} twice.")
            texts[row["id"]] = row["text"]
        both = sorted(texts.keys() & reworded.keys())
        if both:
            raise SystemExit(f"{both[0]} is reworded in more than one wording file.")
        # An empty file, or one made from another question set, would leave its questions
        # in template wording with nothing to show for it but a count in the summary.
        if not texts.keys() & asked:
            raise SystemExit(f"{file} rewords none of the questions this run asks.")
        reworded |= texts
    return [
        r | {"text": reworded[r["id"]], "wording": "reworded"}
        if r["id"] in reworded
        else r | {"wording": "written by hand" if r["type"] == "hand_off" else "template"}
        for r in rows
    ]


def wording_inputs(wording: list[Path] | None) -> dict[str, Path]:
    """The wording files as inputs of the run record: `wording`, then `wording_2` and so on."""
    return {
        "wording" if position == 1 else f"wording_{position}": file
        for position, file in enumerate(wording or [], 1)
    }


def chosen(args: argparse.Namespace) -> dict:
    """Which questions were asked. The split is recorded only when one was asked for, so
    the record of a run made before the option existed still matches."""
    return {"subset": args.subset} | ({"split": args.split} if args.split else {})


def settings(args: argparse.Namespace) -> dict:
    return {
        "model": args.model,
        "prompt": args.prompt,
        "retriever": args.retriever,
        "num_ctx": NUM_CTX,
        "top_k": args.top_k,
        "thinking": args.thinking,
    } | retrieval_changes(args)


def rerank_depth(args: argparse.Namespace) -> int | None:
    """How many of the search's best are reranked, or None where nothing is. Stops on a
    depth given with no reranker, and on one below the number shown."""
    if not args.rerank:
        if args.rerank_depth is not None:
            raise SystemExit("--rerank-depth is given without --rerank, so nothing is reranked.")
        return None
    depth = RERANK_DEPTH if args.rerank_depth is None else args.rerank_depth
    if depth < args.top_k:
        raise SystemExit(
            f"--rerank-depth {depth} is below --top-k {args.top_k}: the reranker would be "
            "given fewer documents than are shown."
        )
    return depth


def retrieval_changes(args: argparse.Namespace) -> dict:
    """The reranker and search by section, each recorded only when it is used, so the
    record of a run made before the options existed still matches."""
    depth = rerank_depth(args)
    reranked = {"reranker": args.rerank.name, "rerank_depth": depth} if args.rerank else {}
    return reranked | ({"by_section": True} if args.sections else {})


def built_with(index: Retriever) -> dict:
    """What the search was built from beyond the options, read from the search itself."""
    first = getattr(index, "first", index)
    reranker = getattr(index, "reranker", None)
    found: dict[str, Any] = {}
    if isinstance(first, KeywordIndex) and first.by_section:
        found |= {
            "documents_cut_into_sections": first.documents_cut,
            "index_entries": len(first.paths),
        }
    if reranker:
        # Where the reranker's files are from, as its folder says, and the most tokens
        # of a pair it is given.
        found |= {"reranker_source": reranker.source, "reranker_tokens": RERANKER_TOKENS}
    return found


def sent_with(args: argparse.Namespace, client: OllamaClient) -> dict:
    """What every request of a run carries beyond the settings a run is chosen by."""
    return {
        "temperature": client.temperature,
        "thinking": args.thinking,
        "max_reply_tokens": reply_limit(args.thinking),
        # The prompt's name can stay while its text is edited, so the text is recorded.
        # The system text only. How the documents and the question are laid out after
        # it is code, and the commit covers that.
        "system_prompt_sha256": hashlib.sha256(PROMPTS[args.prompt].encode()).hexdigest(),
        "reply_schema_sha256": hashlib.sha256(
            json.dumps(SCHEMA, sort_keys=True).encode()
        ).hexdigest(),
    }


def settings_of(out: Path) -> dict:
    """The settings a saved run was made with, from its record and not the command line."""
    made = json.loads((out / "run.json").read_text(encoding="utf-8"))["settings"]
    # A run made before thinking was recorded has no entry for it, and is shown without.
    names = ("model", "prompt", "retriever", "num_ctx", "top_k", "thinking")
    changes: tuple[str, ...] = ("reranker", "rerank_depth", "reranker_source", "reranker_tokens")
    changes += ("by_section", "documents_cut_into_sections", "index_entries")
    return {key: made[key] for key in names + changes if key in made}


def rescore(args: argparse.Namespace) -> dict:
    """Score the saved replies again, after a change to the scoring rules. No model is called.

    The answer key is the question file the run was made from. A rebuilt file can hold
    another key for the same question, and replies given from one set of documents would
    then be scored by the key of another, so a different file stops the rescore, and so
    does a run folder with no record of what it was made from.
    """
    if not (args.out / "run.json").exists():
        raise SystemExit(
            f"{args.out} has no run.json, so the question file and settings it was made "
            "with are not known, and its replies cannot be scored again against them."
        )
    provenance.same_input(args.out, "questions", args.questions)
    by_id = {q["id"]: q for q in load_questions(args.questions, None, None)}
    results = args.out / "results.jsonl"
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
    rows = [row | score(by_id[row["id"]], row["action"], row.get("reply", "")) for row in rows]
    made_with = settings_of(args.out)
    provenance.replace_rows(results, rows)
    # The replies are the run's; the scores are from the rules at this commit. The note
    # goes in run.json, which is what a comparison of two runs reads.
    made = provenance.mark_rescored(args.out)
    summary = (
        made_with
        | {"produced_by": made, "rescored_at_commit": provenance.commit()}
        | summarise(rows)
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run(args: argparse.Namespace) -> dict:
    questions = load_questions(args.questions, args.subset, args.wording, args.split)
    if args.limit:
        questions = questions[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / "results.jsonl"
    done = (
        {json.loads(line)["id"] for line in results.read_text(encoding="utf-8").splitlines()}
        if results.exists()
        else set()
    )
    models = [args.model] + ([EMBEDDING_MODEL] if args.retriever != "keyword" else [])
    # The options are checked and the search is built before anything is written, so a
    # command that cannot run leaves no record behind it.
    if args.rerank and not args.rerank.is_dir():
        raise SystemExit(f"{args.rerank} is not a folder, so there is no reranker to load.")
    index = make_retriever(
        args.retriever,
        args.kb,
        args.base_url,
        reranker=args.rerank,
        rerank_depth=rerank_depth(args) or RERANK_DEPTH,
        by_section=args.sections,
    )
    client = OllamaClient(args.model, num_ctx=NUM_CTX, base_url=args.base_url, seed=0)
    made = provenance.record(
        args.out,
        models=provenance.model_digests(models, args.base_url),
        inputs={"questions": args.questions}
        | provenance.kb_inputs(args.kb)
        | wording_inputs(args.wording)
        # The reranker's folder: its weights, its tokenizer and the note of where they are from.
        | ({"reranker": args.rerank} if args.rerank else {}),
        rows_already=len(done),
        settings=settings(args)
        | chosen(args)
        | {"limit": args.limit, "seed": client.seed}
        | sent_with(args, client)
        | built_with(index),
        base_url=args.base_url,
    )
    # The answer key is opened only here, after retrieval, to score what was retrieved.
    manifest = [
        json.loads(line)
        for line in (args.kb / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    relevance = DocumentIndex([record | {"doc_id": record["path"]} for record in manifest])
    with results.open("a", encoding="utf-8") as handle:
        for position, question in enumerate(questions, 1):
            if question["id"] in done:
                continue
            row = answer(client, index, question, PROMPTS[args.prompt], args.top_k, args.thinking)
            row |= retrieval_measures(
                question,
                row["retrieved"],
                relevance,
                # A row with no section among its five still belongs to a run by section.
                row.get("retrieved_sections", [0] * len(row["retrieved"]))
                if args.sections
                else None,
            )
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{position}/{len(questions)} {row['correct']!s:5} [{row['type']}]", flush=True)
    client.close()
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
    summary = settings(args) | built_with(index) | {"produced_by": made} | summarise(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--subset", help="smoke, nightly, gold or gold_blind")
    parser.add_argument("--split", choices=("development", "held_out"))
    parser.add_argument(
        "--wording",
        type=data_path,
        nargs="+",
        help="one or more reworded.jsonl files from chihozhwagroup.rewording",
    )
    parser.add_argument("--out", type=data_path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="baseline")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="keyword")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--thinking", action="store_true", help="let the model think first")
    parser.add_argument("--rerank", type=data_path, help="a folder with a reranker's files")
    parser.add_argument("--rerank-depth", type=int, help=f"default {RERANK_DEPTH}")
    parser.add_argument("--sections", action="store_true", help="search and show sections")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--rescore", action="store_true", help="score saved replies again")
    args = parser.parse_args()
    print(json.dumps((rescore if args.rescore else run)(args), indent=2))


if __name__ == "__main__":
    main()
