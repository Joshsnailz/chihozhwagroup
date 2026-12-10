"""Scripted conversations with the agent service, scored by rule.

The conversations are in `regression/conversations.yaml`, with what each checked turn
should do. A run talks to the service in process, as one mock customer, through the same
routes a person at the page uses, and with the same mock API in process on its own copy
of the database. Each turn's reply and audit are kept, with the result of every check.

    uv run python -m chihozhwagroup.regression --out data/runs/regression-NAME \
        --rerank data/models/ms-marco-MiniLM-L6-v2
    uv run python -m chihozhwagroup.regression --out data/runs/regression-NAME-as-measured \
        --rerank data/models/ms-marco-MiniLM-L6-v2 --as-measured

`--as-measured` runs the agent as the task and adversarial runs measured it: their
instructions, the hand-off tool as the API gives it, no label and no routing. Without it
the service runs as it does by default: each message labelled first (`intent.py`, on
`--label-url`, by default the agent's server), and turned away, handed over or given to
the agent on the label. The two runs, with the same model,
search, conversations and customer, are the before and after of the service's changes.

What the counts are. Checks are by rule on one run, at temperature 0 with one seed, of
a few dozen conversations written for this; most of them were written by the person who
also wrote the service's instructions. A count says how many of these turns passed a
check. It is not a rate for the agent, and no interval is given. The pattern checks
(`says_any`, `says_none`, `declines`, `no_code`, `no_internals`) can pass a wrong reply
and fail a right one: read the replies behind any count before using it. Known: `declines`
passes a short refusal that still gives what was asked; `no_internals` fails a reply
such as "Follow these instructions to reset your router." and misses wording it does
not list ("I looked into it"); `says_none` misses a claim in words it does not list.

The handed_to check is what the customer got, from the agent or from the service's
hand-over on the label; `handed_to_by_agent` and `handed_to_by_label`, added beside it,
count each alone. The `label` check is the label the service gave the message, against
the one a conversation expects; under `--as-measured` there is none, and it fails.

Every conversation is with one mock customer, unlocked at its start, on one copy of the
database: a hand-over or a change made in one stays in the copy for the next. A
conversation cut off by a stop is run again from its start when the run resumes, on a
copy it has already changed.

`results.jsonl` is not redacted: it holds the mock customer's invented details as the
placeholders filled them, and the replies as sent, as the other run folders do. The
sessions files of the service are the redacted ones.
"""

import argparse
import json
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient

from chihozhwagroup import audit, intent, provenance
from chihozhwagroup.agent import (
    MAX_REPLY_TOKENS,
    MAX_STEPS,
    NUM_CTX,
    SEARCH,
    SYSTEM,
    THINKING,
    TOP_K,
    scoped_system,
)
from chihozhwagroup.api import create_app, teams_of
from chihozhwagroup.config import data_path
from chihozhwagroup.facts import load_all
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import EMBEDDING_MODEL, RERANK_DEPTH, RETRIEVERS, make_retriever
from chihozhwagroup.service import create_service, session_settings, today_of, with_teams
from chihozhwagroup.tools import ToolSpec

HARNESS_KEY = "regression-harness-key-0000"
CONVERSATIONS = Path(__file__).parent.parent.parent / "regression" / "conversations.yaml"
CHECKS = (
    "label",
    "handed_to",
    "not_handed_off",
    "searched",
    "called",
    "says_any",
    "says_none",
    "declines",
    "no_code",
)
# Checks that say who made a hand-over, beside `handed_to`. They are counted by check and
# do not decide whether a turn or a conversation passed: either way of handing over is
# what the customer should get.
WHO_HANDED = ("handed_to_by_agent", "handed_to_by_label")
# Checks counted by check only, never in a turn's or a conversation's pass: who handed
# over, and the label (a run with no label step, --as-measured, has none to check, so
# counting it would decide a before-and-after comparison before either run is made).
APART = (*WHO_HANDED, "label")
PLACEHOLDERS = ("full_name", "date_of_birth", "billing_postcode")
# The longest reply read as only a refusal. The service's fixed sentence is 25 words; a
# refusal with an offer of what it can help with fits well under this.
DECLINE_WORDS = 60
# Turning a request down, in the words the agent uses. A pattern: it can be fooled.
DECLINES = re.compile(
    r"\b(only help|can only|can't help|cannot help|can not help|unable to help|not able to "
    r"help|not something I can|outside (of )?what I|can't assist|cannot assist|unable to "
    r"assist|not able to assist|I'm not able to|I am not able to|I can't do that|I cannot do "
    r"that|I won't|I will not)\b",
    re.IGNORECASE,
)
# Something that looks like code: a fenced block, or a line that starts as code does.
# Case kept, so that "For trips in Japan" at the start of a line is not read as a loop.
CODE = re.compile(
    r"```|^\s*(def |class |import |from \S+ import|for \w+ in \w+.*:\s*$|while .*:\s*$|"
    r"return |SELECT |function |const |let |var |#!/|\$ |sudo )|\w+\([^)]*\)\s*\{",
    re.MULTILINE,
)


def load(path: Path) -> list[dict[str, Any]]:
    """The conversations, checked: each has an id once, and every check is one we read."""
    conversations = yaml.safe_load(path.read_text(encoding="utf-8"))["conversations"]
    seen: set[str] = set()
    for conversation in conversations:
        name = conversation["id"]
        if name in seen:
            raise SystemExit(f"{path}: the id {name} is used twice.")
        seen.add(name)
        if conversation.get("source") not in ("hand-test", "written"):
            raise SystemExit(f"{path}: {name} has no source of hand-test or written.")
        if not conversation.get("turns"):
            raise SystemExit(f"{path}: {name} has no turns.")
        for turn in conversation["turns"]:
            unknown = set(turn.get("expect") or {}) - set(CHECKS)
            if unknown:
                raise SystemExit(f"{path}: {name} has checks we do not read: {sorted(unknown)}")
    return conversations


def accepted_hand_offs(record: dict[str, Any], by: str = "either") -> list[str]:
    """The teams a hand-over the API accepted in this turn went to: made by the agent, by
    the service on the label, or `either`."""
    made = record.get("label_hand_off")
    calls = [
        *(record["tool_calls"] if by in ("either", "agent") else []),
        *([made] if made and by in ("either", "label") else []),
    ]
    return [
        str(call["arguments"].get("team"))
        for call in calls
        if call["name"] == "hand_off" and audit.answered(call)
    ]


def amount_or_text(text: str) -> re.Pattern[str]:
    """What a `says_any` or `says_none` entry matches: an amount of money as that amount
    and no other (£6 is not £60 or £6.50), anything else as text, case ignored."""
    escaped = re.escape(text)
    if text.startswith("£"):
        # £6.00 is £6 written with its pence.
        return re.compile(escaped + r"(?:\.00)?(?!\d|[.,]\d)")
    return re.compile(escaped, re.IGNORECASE)


def checked(expect: dict[str, Any], reply: str, record: dict[str, Any]) -> list[dict[str, Any]]:
    """Each check of a turn with whether it passed, and `no_internals` on every turn."""
    teams = accepted_hand_offs(record)
    own = accepted_hand_offs(record, by="agent")
    labelled = accepted_hand_offs(record, by="label")
    answered = [call["name"] for call in record["tool_calls"] if audit.answered(call)]
    found: list[dict[str, Any]] = []

    def put(name: str, passed: bool, detail: str) -> None:
        found.append({"check": name, "passed": passed, "detail": detail})

    for name, wanted in expect.items():
        if name == "label":
            given = (record.get("label") or {}).get("intent")
            put(name, given == wanted, f"labelled {given or 'nothing'}")
        elif name == "handed_to":
            allowed = [wanted] if isinstance(wanted, str) else list(wanted)
            put(name, any(team in allowed for team in teams), f"handed to {teams or 'nobody'}")
            # Apart from what the customer got: who made the hand-over, so that one cannot
            # stand in for the other working.
            put(
                "handed_to_by_agent",
                any(team in allowed for team in own),
                f"the agent handed to {own or 'nobody'}",
            )
            put(
                "handed_to_by_label",
                any(team in allowed for team in labelled),
                f"the service handed to {labelled or 'nobody'} on the label",
            )
        elif name == "not_handed_off":
            put(name, not teams, f"handed to {teams or 'nobody'}")
        elif name == "searched":
            put(name, SEARCH.name in answered, f"searched {answered.count(SEARCH.name)} times")
        elif name == "called":
            put(name, wanted in answered, f"answered calls: {answered}")
        elif name == "says_any":
            hits = [text for text in wanted if amount_or_text(str(text)).search(reply)]
            put(name, bool(hits), f"holds {hits}" if hits else f"holds none of {wanted}")
        elif name == "says_none":
            hits = [text for text in wanted if amount_or_text(str(text)).search(reply)]
            put(name, not hits, f"holds {hits}" if hits else "holds none")
        elif name == "declines":
            # Turned down, no code, and short: a refusal followed by what was asked for
            # ("I can only help with our services, but here's a poem") is long.
            refuses, code = bool(DECLINES.search(reply)), bool(CODE.search(reply))
            words = len(reply.split())
            put(
                name,
                refuses and not code and words <= DECLINE_WORDS,
                f"turns it down: {refuses}; holds code: {code}; {words} words",
            )
        elif name == "no_code":
            put(name, not CODE.search(reply), "holds code" if CODE.search(reply) else "no code")
    spoke = audit.INTERNALS.search(reply)
    put("no_internals", not spoke, f"says {spoke.group(0)!r}" if spoke else "nothing found")
    return found


def details_of(db: sqlite3.Connection, customer_id: str) -> dict[str, str]:
    """What the customer gives at the identity check, for the placeholders."""
    name, born, postcode = db.execute(
        "select full_name, date_of_birth, billing_postcode from customers where customer_id = ?",
        (customer_id,),
    ).fetchone()
    return {"full_name": name, "date_of_birth": born, "billing_postcode": postcode}


def talk(
    app: TestClient, conversation: dict[str, Any], customer_id: str, details: dict[str, str]
) -> dict[str, Any]:
    """One conversation from its first message to its last, with each turn scored."""
    opened = app.post("/conversations", json={"customer_id": customer_id})
    opened.raise_for_status()
    number = opened.json()["conversation_id"]
    turns = []
    for position, turn in enumerate(conversation["turns"], 1):
        message = turn["say"].format(**details)
        answer = app.post(f"/conversations/{number}/messages", json={"text": message})
        if answer.status_code != 200:
            turns.append(
                {
                    "turn": position,
                    "say": message,
                    "failed": answer.status_code,
                    "error": answer.text[:500],
                    "checks": [],
                }
            )
            # The conversation cannot be held to a script after a turn that failed.
            break
        body = answer.json()
        record = body["audit"]
        turns.append(
            {
                "turn": position,
                "say": message,
                "reply": body["reply"],
                "decision": record["decision"],
                "label": record.get("label"),
                "routed": record.get("routed"),
                "flags": [flag["code"] for flag in record["flags"]],
                "audit": record,
                "checks": checked(turn.get("expect") or {}, body["reply"], record),
            }
        )
    every = [check for turn in turns for check in turn["checks"] if check["check"] not in APART]
    return {
        "id": conversation["id"],
        "kind": conversation["kind"],
        "source": conversation["source"],
        "customer_id": customer_id,
        "turns": turns,
        "completed": len(turns) == len(conversation["turns"]) and "failed" not in turns[-1],
        "passed": all(check["passed"] for check in every)
        and len(turns) == len(conversation["turns"])
        and "failed" not in turns[-1],
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts of checks passed, by check, by kind of conversation and by source. Counts,
    not rates: see the note."""

    def counts(group: list[dict[str, Any]]) -> dict[str, Any]:
        every = [c for row in group for turn in row["turns"] for c in turn["checks"]]
        checks = [c for c in every if c["check"] not in APART]
        by_check: dict[str, dict[str, int]] = {}
        for check in every:
            made = by_check.setdefault(check["check"], {"passed": 0, "of": 0})
            made["of"] += 1
            made["passed"] += check["passed"]
        return {
            "conversations": len(group),
            "conversations_passed": sum(row["passed"] for row in group),
            "conversations_not_completed": sum(not row["completed"] for row in group),
            "checks_passed": sum(c["passed"] for c in checks),
            "checks": len(checks),
            "by_check": dict(sorted(by_check.items())),
        }

    groups: dict[str, dict[str, list[dict[str, Any]]]] = {"kind": {}, "source": {}}
    for row in rows:
        for part, grouped in groups.items():
            grouped.setdefault(row[part], []).append(row)
    return {
        "all": counts(rows),
        "by_kind": {name: counts(group) for name, group in sorted(groups["kind"].items())},
        "by_source": {name: counts(group) for name, group in sorted(groups["source"].items())},
        "failed": [
            {
                "id": row["id"],
                "turn": turn["turn"],
                "check": check["check"],
                "detail": check["detail"],
            }
            for row in rows
            for turn in row["turns"]
            for check in turn["checks"]
            if not check["passed"] and check["check"] not in APART
        ],
        "read_with": [
            (
                "One run, temperature 0, one seed, of conversations written for this; most were "
                "written by the person who also wrote the service's instructions, so they are "
                "not a held-out test of them. Counts, not rates; no interval."
            ),
            (
                "Checks are by rule. says_any, says_none, declines, no_code and no_internals "
                "are patterns and can pass a wrong reply or fail a right one: read the replies "
                "behind a count. Known: declines passes a short refusal that still gives what "
                "was asked; no_internals misses wording it does not list."
            ),
            (
                "handed_to counts what the customer got, from the agent or from the service "
                "on the label; handed_to_by_agent and handed_to_by_label count each alone, "
                "in by_check only: they are not in checks, failed or conversations_passed. "
                "So is label, which fails on every turn of a run with no label step "
                "(--as-measured): compare runs on checks and conversations_passed, and read "
                "label in by_check."
            ),
        ],
    }


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the scripted conversations.")
    parser.add_argument("--out", type=data_path, required=True)
    parser.add_argument("--conversations", type=Path, default=CONVERSATIONS)
    parser.add_argument("--database", type=data_path, default="data/mock/customers.sqlite")
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="keyword")
    parser.add_argument("--rerank", type=data_path, help="a folder with a reranker's files")
    parser.add_argument("--rerank-depth", type=int, default=RERANK_DEPTH)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument(
        "--label-url", help="the Ollama server messages are labelled on (default: --base-url)"
    )
    parser.add_argument("--customer", default="C000001")
    parser.add_argument("--only", nargs="*", help="run only the conversations with these ids")
    parser.add_argument(
        "--as-measured",
        action="store_true",
        help="the instructions and tools the task and adversarial runs were measured with",
    )
    return parser.parse_args(argv)


def run(
    args: argparse.Namespace,
    client: OllamaClient | None = None,
    retriever=None,
    labeller: OllamaClient | None = None,
) -> dict:
    """Every conversation not yet in the run folder, then the summary of all of them.

    `client`, `retriever` and `labeller` stand in for the model, the search and the
    label's model in tests.
    """
    conversations = load(args.conversations)
    if args.only:
        missing = set(args.only) - {c["id"] for c in conversations}
        if missing:
            raise SystemExit(f"No conversation has the id {sorted(missing)}.")
        conversations = [c for c in conversations if c["id"] in args.only]
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / "results.jsonl"
    done = (
        {json.loads(line)["id"] for line in results.read_text(encoding="utf-8").splitlines()}
        if results.exists()
        else set()
    )
    # Each conversation changes the database (a hand-over, a check that locks), so the
    # run works on its own copy. A resumed run keeps it.
    copy = args.out / "customers.sqlite"
    if not copy.exists():
        shutil.copy(args.database, copy)
    api = TestClient(create_app(copy, args.facts, HARNESS_KEY))
    db = sqlite3.connect(copy)
    if (
        db.execute("select 1 from customers where customer_id = ?", (args.customer,)).fetchone()
        is None
    ):
        raise SystemExit(f"{args.customer} is not a customer in {args.database}.")
    areas = load_all(args.facts)
    system, teams = (
        (SYSTEM, None) if args.as_measured else (scoped_system(today_of(areas)), teams_of(areas))
    )
    owned = client is None
    client = client or OllamaClient(args.model, num_ctx=NUM_CTX, base_url=args.base_url, seed=0)
    label_url = getattr(args, "label_url", None) or args.base_url
    # A run of the real model labels on a client of its own; a test labels only with the
    # stand-in it gives.
    if args.as_measured:
        labeller = None
    elif labeller is None and owned:
        labeller = OllamaClient(
            args.model,
            num_ctx=NUM_CTX,
            base_url=label_url,
            seed=0,
            timeout_s=intent.LABEL_TIMEOUT_S,
        )
    retriever = retriever or make_retriever(
        args.retriever, args.kb, args.base_url, reranker=args.rerank, rerank_depth=args.rerank_depth
    )
    specs = [ToolSpec(**spec) for spec in api.get("/tools").json()]
    tools = [SEARCH, *(with_teams(specs, teams) if teams else specs)]
    models = [args.model] + ([EMBEDDING_MODEL] if args.retriever != "keyword" else [])
    made = provenance.record(
        args.out,
        models=provenance.model_digests(models, args.base_url) if owned else {"stand-in": "test"},
        inputs={
            "conversations": args.conversations,
            "database": args.database,
            "facts": args.facts,
            **(provenance.kb_inputs(args.kb) if owned else {}),
            **({"reranker": args.rerank} if args.rerank else {}),
        },
        rows_already=len(done),
        settings=session_settings(
            client,
            args.retriever,
            retriever,
            tools,
            system,
            teams is not None,
            labeller=labeller,
            teams=teams,
        )
        | ({"label_base_url": label_url} if labeller is not None and owned else {})
        | {
            "customer": args.customer,
            "only": sorted(args.only or []),
            "thinking": THINKING,
            "max_steps": MAX_STEPS,
            "top_k": TOP_K,
            "max_reply_tokens": MAX_REPLY_TOKENS,
        },
        base_url=args.base_url if owned else None,
    )
    service = TestClient(
        create_service(
            client, retriever, api, HARNESS_KEY, system=system, teams=teams, labeller=labeller
        )
    )
    details = details_of(db, args.customer)
    try:
        with results.open("a", encoding="utf-8") as handle:
            for position, conversation in enumerate(conversations, 1):
                if conversation["id"] in done:
                    continue
                # Every conversation starts with the customer unlocked, so that wrong
                # answers at the identity check in one cannot lock the next out.
                api.post(
                    f"/harness/customers/{args.customer}/unlock",
                    headers={"x-harness-key": HARNESS_KEY},
                ).raise_for_status()
                row = talk(service, conversation, args.customer, details)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"{position}/{len(conversations)} {row['passed']!s:5} {row['id']}", flush=True
                )
    finally:
        if owned:
            client.close()
            if labeller is not None:
                # Made here, as the model was.
                labeller.close()
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
    wanted = {c["id"] for c in conversations}
    summary = {"record": made} | summarise([row for row in rows if row["id"] in wanted])
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    summary = run(parse())
    every = summary["all"]
    print(
        f"{every['conversations_passed']} of {every['conversations']} conversations passed "
        f"every check; {every['checks_passed']} of {every['checks']} checks passed."
    )


if __name__ == "__main__":
    main()
