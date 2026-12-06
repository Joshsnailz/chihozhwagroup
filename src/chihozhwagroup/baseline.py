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
  not think. `max_reply_tokens` in the run record is the number sent. A row whose
  thinking runs into it has no reply and is a failure, counted wrong.
- Where the reply came, `prompt_tokens` is the prompt and the thinking together
  (Ollama counts the thinking with the prompt once the reply has started) and
  `output_tokens` is the reply alone. Where the thinking was cut off at the limit,
  `prompt_tokens` is the prompt alone and `output_tokens` is the thinking. So the
  summary's `median_prompt_tokens` is not the size of the prompt in such a run.
- `first_token_s` is the first thinking token. The customer's wait is
  `first_reply_token_s`, the first token of the reply, and a row with no reply has
  none: the summary's median and 95th percentile of it are over the replies that came.

Each row of such a run keeps the thinking as the model wrote it.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

from chihozhwagroup import provenance
from chihozhwagroup.config import data_path
from chihozhwagroup.ollama import ContextOverflowError, OllamaClient
from chihozhwagroup.questions import DocumentIndex
from chihozhwagroup.retrieval import EMBEDDING_MODEL, RETRIEVERS, Hit, Retriever, make_retriever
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
    documents = "\n\n".join(
        f"[Document {i}: {hit.path}]\n{hit.text}" for i, hit in enumerate(hits, 1)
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
    hits = index.search(question["text"], top_k)
    row: dict[str, Any] = {
        "id": question["id"],
        "type": question["type"],
        "split": question["split"],
        "wording": question.get("wording", "template"),
        "text": question["text"],
        "retrieved": [hit.path for hit in hits],
    }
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


def percentile_95(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return round(statistics.quantiles(values, n=20, method="inclusive")[-1], 2)


def retrieval_measures(question: dict, retrieved: list[str], relevance: DocumentIndex) -> dict:
    """Whether the documents the model was shown stated what the answer needs."""
    if not question["needs"]:
        return {}
    relevant = relevance.relevant(question["needs"])
    covered = set().union(*(relevant.get(path, set()) for path in retrieved))
    return {
        "any_relevant_retrieved": any(path in relevant for path in retrieved),
        "all_needs_retrieved": len(covered) == len(question["needs"]),
    }


def rate(values: list[Any]) -> float | None:
    known = [v for v in values if v is not None]
    return round(sum(1 for v in known if v) / len(known), 4) if known else None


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
        thought = (
            {
                "median_first_reply_token_s": round(statistics.median(replied), 2),
                "p95_first_reply_token_s": percentile_95(replied),
            }
            if replied
            else {}
        )
        return {
            "questions": len(group),
            # The score a change is decided on. A hand-off on a question to decline is
            # wrong here: were it left out, the questions scored would depend on the
            # model's own action.
            "correct": rate([r["correct"] for r in group]),
            # The same score with those hand-offs counted right, to show how much rests
            # on them. It is not an upper bound: where a hand-off is the right thing to
            # do, a decline is wrong, and no label yet says which questions those are.
            "correct_if_a_hand_off_on_a_decline_counts": rate(
                [
                    True
                    if r["expected"] == "decline" and r["action"] == "hand_off"
                    else r["correct"]
                    for r in group
                ]
            ),
            "decline_questions": decline_counts(group),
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
        } | thought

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
    }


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
    return {key: made[key] for key in names if key in made}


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
    client = OllamaClient(args.model, num_ctx=NUM_CTX, base_url=args.base_url, seed=0)
    made = provenance.record(
        args.out,
        models=provenance.model_digests(models, args.base_url),
        inputs={"questions": args.questions}
        | provenance.kb_inputs(args.kb)
        | wording_inputs(args.wording),
        rows_already=len(done),
        settings=settings(args)
        | chosen(args)
        | {"limit": args.limit, "seed": client.seed}
        | sent_with(args, client),
        base_url=args.base_url,
    )
    index = make_retriever(args.retriever, args.kb, args.base_url)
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
            row |= retrieval_measures(question, row["retrieved"], relevance)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{position}/{len(questions)} {row['correct']!s:5} [{row['type']}]", flush=True)
    client.close()
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
    summary = settings(args) | {"produced_by": made} | summarise(rows)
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
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--rescore", action="store_true", help="score saved replies again")
    args = parser.parse_args()
    print(json.dumps((rescore if args.rescore else run)(args), indent=2))


if __name__ == "__main__":
    main()
