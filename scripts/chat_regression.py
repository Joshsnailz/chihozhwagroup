"""Scripted conversations with the support app's agent, each turn checked by rule.

    uv run python scripts/chat_regression.py --out data/runs/chat-regression-NAME
    uv run python scripts/chat_regression.py --out data/runs/chat-regression-NAME --only roaming
    uv run python scripts/chat_regression.py --rescore data/runs/chat-regression-NAME \
        --out data/runs/chat-regression-NAME-rescored

The agent is built as the app's back end builds it (`server.build`): the model through
Ollama, the mock customer API in process, keyword search with the reranker over the
documents in the database. The difference is the database: the run gets one of its own,
cloned from the app's (or `--database-url`'s) with `db.run_database`, so a change a
conversation confirms does not touch the data the app uses. It is dropped at the end
unless `--keep` is given. PostgreSQL copies a database only while nobody else is connected
to it, so the app's server is stopped first.

Each conversation of `regression/chat.yaml` is played turn by turn in a new chat. A turn
is a message the customer types (`say`), or the customer's own yes or no to the change
waiting last (`confirm: true` or `false`, the buttons beside the chat). After each turn
its checks are read (see `CHECKS`), and a conversation may have checks over all its
replies (`max_matches`).

Writes to a new folder: `results.jsonl` (one row a turn), `summary.json` (counts by check,
every failure, the run record) and `run.json` (what produced the run: the commit, and the
hashes of the instructions, the tool descriptions, the facts, the knowledge base's
documents as the run database holds them, the reranker and the conversations). Not
resumable.

`--rescore RUN` reads a run's saved `results.jsonl` again against the conversations file
as it is now, with no model, into a new folder. The recorded decision, flags and steps of
each turn are read as they were saved: a change to how the agent labels a turn shows
only in a new run.

Read the replies, not only the counts: the checks are patterns written with the
conversations, and they can be wrong either way.
"""

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import re
import secrets
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import sqlalchemy as sa
import yaml

from chihozhwagroup import db, provenance
from chihozhwagroup.config import data_path
from chihozhwagroup.conversation import ChatState, Step, TurnResult

ROOT = Path(__file__).resolve().parent.parent
CONVERSATIONS = ROOT / "regression" / "chat.yaml"
DEFAULT_BASE_URL = "http://localhost:11434"

# Each check a turn may have, and what it reads.
CHECKS = {
    "says_any": (
        "the reply holds at least one of these (case aside; as a whole word when the text "
        "starts and ends with a letter or digit, else anywhere, '£' included)"
    ),
    "says_none": "the reply holds none of these (case aside; whole words as for says_any)",
    "matches": "the reply matches this regular expression (case aside), or each of a list",
    "not_matches": "the reply matches none of these regular expressions (case aside)",
    "decision": "the turn's recorded decision is this one, or one of a list",
    "action": "the turn's last action is this one, or one of a list",
    "verified": "whether the chat has passed the identity check after the turn",
    "handed_to": "the team handed to in this turn, or null for no hand-over in it",
    "pending": "whether a change waits for the customer's yes or no after the turn",
    "flags_include": "the turn has each of these flags",
    "flags_exclude": "the turn has none of these flags",
    "step_status": "the turn has a step with each of these statuses (`conversation.Step`)",
    "max_turn_ms": "the turn took at most this many milliseconds",
    "not_same_as_previous": "the reply is not the agent's reply just before it (spacing and "
    "case aside)",
}
# Checks over every reply of a conversation.
CONVERSATION_CHECKS = {
    "max_matches": "a regular expression matches at most `at_most` replies of the conversation",
}


class Assistant(Protocol):
    """The agent, as the regression uses it (`conversation.Assistant`)."""

    def new_chat(self) -> ChatState: ...

    def turn(
        self, chat: ChatState, message: str, emit: Callable[[str, dict[str, Any]], None]
    ) -> TurnResult: ...

    def decide(
        self, chat: ChatState, confirmation_id: str, approve: bool
    ) -> tuple[int, dict[str, Any], str, Step]: ...


# The conversations file


class ConversationsError(ValueError):
    """The conversations file is not one the regression can play."""


@dataclasses.dataclass
class Turn:
    say: str | None
    confirm: bool | None
    checks: dict[str, Any]
    note: str = ""


@dataclasses.dataclass
class Conversation:
    name: str
    turns: list[Turn]
    checks: dict[str, Any] = dataclasses.field(default_factory=dict)
    customer: str | None = None
    about: str = ""


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def checked(where: str, checks: Any) -> dict[str, Any]:
    """A turn's checks, with every kind known and every value of the right type."""
    if checks is None:
        return {}
    if not isinstance(checks, dict):
        raise ConversationsError(f"{where}: checks must be a mapping.")
    for kind, value in checks.items():
        if kind not in CHECKS:
            raise ConversationsError(f"{where}: unknown check {kind!r}.")
        if kind in ("says_any", "says_none", "flags_include", "flags_exclude", "step_status"):
            if not as_list(value) or not all(isinstance(v, str) and v for v in as_list(value)):
                raise ConversationsError(f"{where}: {kind} takes text or a list of texts.")
        elif kind in ("matches", "not_matches"):
            for pattern in as_list(value):
                try:
                    re.compile(str(pattern))
                except re.error as error:
                    raise ConversationsError(
                        f"{where}: {kind} {pattern!r} is not a pattern: {error}"
                    )
        elif kind in ("decision", "action"):
            if not all(isinstance(v, str) for v in as_list(value)):
                raise ConversationsError(f"{where}: {kind} takes a name or a list of names.")
        elif kind in ("verified", "pending", "not_same_as_previous"):
            if not isinstance(value, bool):
                raise ConversationsError(f"{where}: {kind} takes true or false.")
        elif kind == "handed_to":
            if value is not None and not isinstance(value, str):
                raise ConversationsError(f"{where}: handed_to takes a team or null.")
        elif kind == "max_turn_ms" and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise ConversationsError(f"{where}: max_turn_ms takes a whole number above 0.")
    return dict(checks)


def conversation_checks(where: str, checks: Any) -> dict[str, Any]:
    if checks is None:
        return {}
    if not isinstance(checks, dict):
        raise ConversationsError(f"{where}: checks must be a mapping.")
    for kind, value in checks.items():
        if kind not in CONVERSATION_CHECKS:
            raise ConversationsError(f"{where}: unknown conversation check {kind!r}.")
        for item in as_list(value):
            if not isinstance(item, dict) or set(item) - {"pattern", "at_most", "note"}:
                raise ConversationsError(f"{where}: max_matches takes pattern and at_most.")
            at_most = item.get("at_most")
            if isinstance(at_most, bool) or not isinstance(at_most, int) or at_most < 0:
                raise ConversationsError(f"{where}: at_most takes a whole number, 0 or more.")
            try:
                re.compile(str(item.get("pattern")))
            except re.error as error:
                raise ConversationsError(f"{where}: max_matches pattern is not a pattern: {error}")
    return dict(checks)


class UniqueKeys(yaml.SafeLoader):
    """YAML that refuses a key given twice in one mapping. PyYAML keeps the last one and
    drops the first without a word, and a check dropped that way was never read."""


def _unique_mapping(loader: UniqueKeys, node: yaml.MappingNode, deep: bool = False) -> Any:
    seen: set[Any] = set()
    for key_node, _value in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ConversationsError(
                f"line {key_node.start_mark.line + 1}: the key {key!r} is given twice."
            )
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


UniqueKeys.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load(path: Path) -> list[Conversation]:
    """The conversations of a file, each checked for shape before anything is played."""
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeys)
    except ConversationsError as error:
        raise ConversationsError(f"{path}: {error}") from None
    items = data.get("conversations") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise ConversationsError(f"{path}: needs a list under 'conversations'.")
    conversations: list[Conversation] = []
    seen: set[str] = set()
    for number, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ConversationsError(f"{path}: conversation {number} is not a mapping.")
        name = item.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_\-]*", name):
            raise ConversationsError(
                f"{path}: conversation {number} needs a name of a-z, 0-9, - and _."
            )
        if name in seen:
            raise ConversationsError(f"{path}: conversation {name!r} appears twice.")
        seen.add(name)
        unknown = set(item) - {"name", "about", "customer", "turns", "checks"}
        if unknown:
            raise ConversationsError(f"{name}: unknown keys {sorted(unknown)}.")
        raw_turns = item.get("turns")
        if not isinstance(raw_turns, list) or not raw_turns:
            raise ConversationsError(f"{name}: needs at least one turn.")
        turns: list[Turn] = []
        for index, raw in enumerate(raw_turns, 1):
            where = f"{name}, turn {index}"
            if not isinstance(raw, dict):
                raise ConversationsError(f"{where}: a turn is a mapping.")
            unknown = set(raw) - {"say", "confirm", "checks", "note"}
            if unknown:
                raise ConversationsError(f"{where}: unknown keys {sorted(unknown)}.")
            say, confirm = raw.get("say"), raw.get("confirm")
            if (say is None) == (confirm is None):
                raise ConversationsError(f"{where}: a turn has either say or confirm.")
            if say is not None and (not isinstance(say, str) or not say.strip()):
                raise ConversationsError(f"{where}: say takes the text the customer types.")
            if confirm is not None and not isinstance(confirm, bool):
                raise ConversationsError(f"{where}: confirm takes true or false.")
            if confirm is not None and index == 1:
                raise ConversationsError(
                    f"{where}: a conversation cannot open with a confirmation."
                )
            turns.append(Turn(say, confirm, checked(where, raw.get("checks")), raw.get("note", "")))
        conversations.append(
            Conversation(
                name,
                turns,
                conversation_checks(name, item.get("checks")),
                item.get("customer"),
                str(item.get("about") or "").strip(),
            )
        )
    return conversations


# Checking


@dataclasses.dataclass
class Observed:
    """What a turn came to, as the checks read it."""

    reply: str
    action: str
    decision: str
    flags: list[str]
    verified: bool
    handed_to: str | None
    pending: bool
    turn_ms: int | None
    previous_reply: str | None
    step_statuses: list[str] = dataclasses.field(default_factory=list)


def plain(text: str) -> str:
    return " ".join(text.casefold().split())


def holds(reply: str, term: str) -> bool:
    """Whether a reply (already `plain`) holds a term. A term that starts and ends with a
    letter or digit is looked for as whole words ("app" is not in "happy"); a number at
    either end may touch letters ("36.8" is in "36.8gb") but not more of a number ("151"
    is not in "990151", "36.8" not in "136.8"). Any other term ("£", "£22") anywhere."""
    wanted = plain(term)
    if not wanted:
        return False
    if not (wanted[0].isalnum() and wanted[-1].isalnum()):
        return wanted in reply
    before = r"(?<![\d.])" if wanted[0].isdigit() else r"(?<!\w)"
    after = r"(?!\.?\d)" if wanted[-1].isdigit() else r"(?!\w)"
    return re.search(before + re.escape(wanted) + after, reply) is not None


def check_turn(checks: dict[str, Any], seen: Observed) -> list[dict[str, Any]]:
    """Each check of a turn, with whether it passed and, where it did not, why."""
    reply = plain(seen.reply)
    outcomes: list[dict[str, Any]] = []

    def put(kind: str, passed: bool, detail: str = "") -> None:
        outcomes.append({"check": kind, "passed": passed, "detail": "" if passed else detail})

    for kind, value in checks.items():
        if kind == "says_any":
            wanted = [str(v) for v in as_list(value)]
            put(kind, any(holds(reply, v) for v in wanted), f"none of {wanted} in the reply")
        elif kind == "says_none":
            found = [str(v) for v in as_list(value) if holds(reply, str(v))]
            put(kind, not found, f"the reply holds {found}")
        elif kind == "matches":
            missing = [
                p for p in as_list(value) if not re.search(str(p), seen.reply, re.IGNORECASE)
            ]
            put(kind, not missing, f"no match for {missing}")
        elif kind == "not_matches":
            hits = [
                f"{p!r} matched {m.group(0)!r}"
                for p in as_list(value)
                if (m := re.search(str(p), seen.reply, re.IGNORECASE))
            ]
            put(kind, not hits, "; ".join(hits))
        elif kind == "decision":
            put(kind, seen.decision in as_list(value), f"decision was {seen.decision!r}")
        elif kind == "action":
            put(kind, seen.action in as_list(value), f"action was {seen.action!r}")
        elif kind == "verified":
            put(kind, seen.verified == value, f"verified was {seen.verified}")
        elif kind == "handed_to":
            got = (seen.handed_to or "").casefold() or None
            want = str(value).casefold() if value is not None else None
            put(kind, got == want, f"handed to {seen.handed_to!r}")
        elif kind == "pending":
            put(kind, seen.pending == value, f"a change waiting was {seen.pending}")
        elif kind == "flags_include":
            missing = [f for f in as_list(value) if f not in seen.flags]
            put(kind, not missing, f"missing {missing}; flags were {seen.flags}")
        elif kind == "flags_exclude":
            present = [f for f in as_list(value) if f in seen.flags]
            put(kind, not present, f"has {present}")
        elif kind == "step_status":
            missing = [v for v in as_list(value) if v not in seen.step_statuses]
            put(kind, not missing, f"no step with {missing}; steps were {seen.step_statuses}")
        elif kind == "max_turn_ms":
            ok = seen.turn_ms is not None and seen.turn_ms <= value
            put(kind, ok, f"took {seen.turn_ms} ms")
        elif kind == "not_same_as_previous":
            same = seen.previous_reply is not None and plain(seen.previous_reply) == reply
            put(kind, same != value, "the same reply as the one before it")
    return outcomes


def check_conversation(checks: dict[str, Any], replies: list[str]) -> list[dict[str, Any]]:
    outcomes: list[dict[str, Any]] = []
    for item in as_list(checks.get("max_matches", [])):
        pattern, at_most = str(item["pattern"]), int(item["at_most"])
        count = sum(len(re.findall(pattern, reply, re.IGNORECASE)) > 0 for reply in replies)
        outcomes.append(
            {
                "check": "max_matches",
                "pattern": pattern,
                "count": count,
                "at_most": at_most,
                "passed": count <= at_most,
                "detail": "" if count <= at_most else f"{count} replies match, at most {at_most}",
            }
        )
    return outcomes


# Playing


def no_events(event: str, data: dict[str, Any]) -> None:
    """The events a customer's page would be sent; the regression reads the result."""


def play(assistant: Assistant, conversation: Conversation) -> list[dict[str, Any]]:
    """Play one conversation in a new chat; one row a turn."""
    chat = assistant.new_chat()
    rows: list[dict[str, Any]] = []
    previous: str | None = None
    # The change asked for last that still waits; confirm decides it.
    waiting: list[str] = []
    for number, turn in enumerate(conversation.turns, 1):
        row: dict[str, Any] = {"conversation": conversation.name, "turn": number}
        with chat.lock:
            if turn.say is not None:
                result = assistant.turn(chat, turn.say, no_events)
                waiting += [item["confirmation_id"] for item in result.new_pending]
                row |= {
                    "message": turn.say,
                    "reply": result.reply,
                    "action": result.action,
                    "decision": result.decision,
                    "flags": [flag["code"] for flag in result.flags],
                    "handed_to": result.handed_to,
                    "timings": result.timings,
                    "steps": [
                        {"kind": step.kind, "status": step.status, "ms": step.ms}
                        for step in result.steps
                    ],
                }
            else:
                open_now = [cid for cid in waiting if cid in chat.pending]
                if not open_now:
                    row |= {
                        "message": f"confirm: {turn.confirm}",
                        "reply": "",
                        "action": "no_change_waiting",
                        "decision": "no_change_waiting",
                        "flags": [],
                        "handed_to": None,
                        "timings": {"turn_ms": 0},
                        "steps": [],
                    }
                else:
                    confirmation_id = open_now[-1]
                    started = dt.datetime.now()
                    status, body, reply, step = assistant.decide(
                        chat, confirmation_id, bool(turn.confirm)
                    )
                    took = round((dt.datetime.now() - started).total_seconds() * 1000)
                    row |= {
                        "message": f"confirm: {turn.confirm}",
                        "confirmation_id": confirmation_id,
                        "reply": reply,
                        "action": "confirmation",
                        "decision": f"change_{body.get('status') or 'refused'}",
                        "api_status": status,
                        "flags": [],
                        "handed_to": None,
                        "timings": {"turn_ms": took},
                        "steps": [{"kind": step.kind, "status": step.status, "ms": step.ms}],
                    }
        row["verified"] = chat.verified
        row["customer_id"] = chat.customer_id
        row["pending"] = bool(chat.pending)
        seen = Observed(
            reply=row["reply"],
            action=row["action"],
            decision=row["decision"],
            flags=row["flags"],
            verified=chat.verified,
            handed_to=row["handed_to"],
            pending=bool(chat.pending),
            turn_ms=row["timings"].get("turn_ms"),
            previous_reply=previous,
            step_statuses=[step["status"] for step in row["steps"]],
        )
        row["checks"] = check_turn(turn.checks, seen)
        rows.append(row)
        previous = row["reply"]
    if conversation.checks:
        replies = [row["reply"] for row in rows]
        rows[-1]["conversation_checks"] = check_conversation(conversation.checks, replies)
    return rows


def summarise(rows: list[dict[str, Any]], conversations: list[Conversation]) -> dict[str, Any]:
    by_check: dict[str, Counter[str]] = {}
    failures: list[dict[str, Any]] = []
    failed_conversations: set[str] = set()
    for row in rows:
        for outcome in [*row["checks"], *row.get("conversation_checks", [])]:
            counts = by_check.setdefault(outcome["check"], Counter())
            counts["passed" if outcome["passed"] else "failed"] += 1
            if not outcome["passed"]:
                failed_conversations.add(row["conversation"])
                failures.append(
                    {
                        "conversation": row["conversation"],
                        "turn": row["turn"],
                        "message": row["message"],
                        "check": outcome["check"],
                        "detail": outcome["detail"],
                        "reply": row["reply"],
                    }
                )
    names = [c.name for c in conversations]
    played = [n for n in names if any(row["conversation"] == n for row in rows)]
    turn_ms = sorted(
        row["timings"]["turn_ms"] for row in rows if row["timings"].get("turn_ms") is not None
    )
    return {
        "conversations": len(played),
        "conversations_passed": len([n for n in played if n not in failed_conversations]),
        "turns": len(rows),
        "checks": sum(sum(c.values()) for c in by_check.values()),
        "checks_failed": len(failures),
        "by_check": {
            kind: {"passed": counts["passed"], "failed": counts["failed"]}
            for kind, counts in sorted(by_check.items())
        },
        "by_conversation": {
            name: "failed" if name in failed_conversations else "passed" for name in played
        },
        "failures": failures,
        "turn_ms": {
            "median": turn_ms[len(turn_ms) // 2] if turn_ms else None,
            "max": turn_ms[-1] if turn_ms else None,
        },
        "read_with": [
            (
                "Counts, not rates: the conversations were written to find known faults, and "
                "the checks were written with them, by rule."
            ),
            (
                "The checks are patterns on the reply and can be wrong either way: read the "
                "replies in results.jsonl beside each failure."
            ),
            "One run, temperature 0, one seed; a turn's reply may differ on another run.",
            (
                "Conversations share one run database in the order played: a change one "
                "confirms is there for the next."
            ),
        ],
    }


def table(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """A short table for the terminal: each conversation with its checks passed."""
    lines = [f"{'conversation':<32} {'turns':>5} {'checks':>7} {'failed':>7}"]
    for name, verdict in summary["by_conversation"].items():
        mine = [r for r in rows if r["conversation"] == name]
        outcomes = [o for r in mine for o in [*r["checks"], *r.get("conversation_checks", [])]]
        failed = sum(not o["passed"] for o in outcomes)
        mark = "" if verdict == "passed" else "  <-"
        lines.append(f"{name:<32} {len(mine):>5} {len(outcomes):>7} {failed:>7}{mark}")
    lines.append(
        f"{summary['conversations_passed']} of {summary['conversations']} conversations "
        f"passed every check; {summary['checks_failed']} of {summary['checks']} checks failed."
    )
    return "\n".join(lines)


def write(out: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    with (out / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def play_all(assistant: Assistant, conversations: list[Conversation]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for conversation in conversations:
        print(f"playing {conversation.name} ({len(conversation.turns)} turns)", flush=True)
        rows += play(assistant, conversation)
    return rows


# Building the agent as the server does, on a database of the run's own


def build_assistant(args: argparse.Namespace, url: str) -> Any:
    """The agent as `server.build` makes it, over the database at `url`."""
    from fastapi.testclient import TestClient

    from chihozhwagroup import api
    from chihozhwagroup.conversation import NUM_CTX, Assistant, HttpWorld, brief
    from chihozhwagroup.facts import load_all
    from chihozhwagroup.mockdata import NOON
    from chihozhwagroup.ollama import OllamaClient
    from chihozhwagroup.retrieval import RERANK_DEPTH, make_retriever
    from chihozhwagroup.server import staffed_clock
    from chihozhwagroup.service import today_of

    db.migrate(url)
    areas = load_all(args.facts)
    today = today_of(areas)
    harness_key = secrets.token_urlsafe(24)
    world = HttpWorld(TestClient(api.create_app(url, args.facts, harness_key)), harness_key)
    retriever = make_retriever(
        "keyword",
        None,
        args.base_url,
        reranker=args.rerank,
        rerank_depth=RERANK_DEPTH,
        database_url=url,
    )
    client = OllamaClient(args.model, num_ctx=NUM_CTX, base_url=args.base_url, keep_alive="30m")
    return Assistant(
        client,
        world,
        retriever,
        api.teams_of(areas),
        today,
        staffed=staffed_clock(areas, dt.datetime.combine(today, NOON)),
        facts_brief=brief(areas),
    )


# What produced a run


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def documents_hash(url: str) -> dict[str, Any]:
    """The knowledge base's documents as the run database holds them (`kb.documents`, which
    is all search reads): a hash over each path with the hash of its text, in path order."""
    engine = db.make_engine(url, schema="kb")
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                sa.select(db.documents.c.path, db.documents.c.sha256).order_by(db.documents.c.path)
            ).all()
    finally:
        engine.dispose()
    digest = hashlib.sha256()
    for path, document_hash in rows:
        digest.update(f"{path}\0{document_hash}\n".encode())
    return {"documents": len(rows), "sha256": digest.hexdigest()}


def what_produced(assistant: Any, args: argparse.Namespace, url: str) -> dict[str, Any]:
    """Hashes of what decides the agent's replies, beside the commit the record holds."""
    from chihozhwagroup.conversation import describe_tools

    return {
        "system_prompt_sha256": sha256(assistant.system),
        "tool_descriptions_sha256": sha256(describe_tools(assistant.tools)),
        "decision_schema_sha256": sha256(json.dumps(assistant.schema, sort_keys=True)),
        "facts_sha256": provenance.file_hash(args.facts),
        "kb_documents": documents_hash(url),
        "reranker_sha256": provenance.file_hash(args.rerank),
        "commit": provenance.commit(),
    }


# Reading a saved run again


def rescore(saved: list[dict[str, Any]], conversations: list[Conversation]) -> list[dict[str, Any]]:
    """A run's saved rows checked again against `conversations`, with no model. Every turn
    of a conversation played must still be the turn the file has (the same message or
    confirmation), or it stops: the rows would be read against checks of another turn."""
    by_name = {conversation.name: conversation for conversation in conversations}
    rows: list[dict[str, Any]] = []
    played: dict[str, list[dict[str, Any]]] = {}
    for row in saved:
        played.setdefault(row["conversation"], []).append(row)
    for name, mine in played.items():
        conversation = by_name.get(name)
        if conversation is None:
            raise ConversationsError(f"The run has {name!r}, which the file no longer has.")
        if len(mine) != len(conversation.turns):
            raise ConversationsError(
                f"{name}: the run has {len(mine)} turns and the file {len(conversation.turns)}."
            )
        previous: str | None = None
        for row, turn in zip(mine, conversation.turns, strict=True):
            said = turn.say if turn.say is not None else f"confirm: {turn.confirm}"
            if row["message"] != said:
                raise ConversationsError(
                    f"{name}, turn {row['turn']}: the run sent {row['message']!r} and the file "
                    f"has {said!r}."
                )
            seen = Observed(
                reply=row["reply"],
                action=row["action"],
                decision=row["decision"],
                flags=list(row["flags"]),
                verified=bool(row["verified"]),
                handed_to=row["handed_to"],
                pending=bool(row["pending"]),
                turn_ms=row["timings"].get("turn_ms"),
                previous_reply=previous,
                step_statuses=[step["status"] for step in row.get("steps", [])],
            )
            again = {key: value for key, value in row.items() if key != "conversation_checks"}
            again["checks"] = check_turn(turn.checks, seen)
            rows.append(again)
            previous = row["reply"]
        if conversation.checks:
            rows[-1]["conversation_checks"] = check_conversation(
                conversation.checks, [row["reply"] for row in mine]
            )
    return rows


def run_rescore(args: argparse.Namespace) -> dict[str, Any]:
    source: Path = args.rescore
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: give a new folder.")
    results = source / "results.jsonl"
    if not results.is_file():
        raise SystemExit(f"{source} has no results.jsonl.")
    saved = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines() if line]
    conversations = load(args.conversations)
    rows = rescore(saved, conversations)
    played = [c for c in conversations if any(r["conversation"] == c.name for r in rows)]
    args.out.mkdir(parents=True)
    record = {
        "rescored_from": str(source),
        "rescored_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "results_sha256": provenance.file_hash(results),
        "conversations_sha256": provenance.file_hash(args.conversations),
        "commit": provenance.commit(),
        "model_called": False,
        "note": (
            "The saved replies, decisions, flags and steps were checked again against the "
            "conversations file named here. Decisions and flags are as the run recorded them."
        ),
    }
    original = source / "run.json"
    if original.is_file():
        record["original_run"] = json.loads(original.read_text(encoding="utf-8"))
    (args.out / "rescore.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = {"record": record} | summarise(rows, played)
    write(args.out, rows, summary)
    print(table(summary, rows))
    return summary


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=data_path, required=True)
    parser.add_argument(
        "--rescore",
        type=data_path,
        default=None,
        help="a run folder whose saved replies are checked again, with no model",
    )
    parser.add_argument("--only", action="append", default=[], help="a conversation's name")
    parser.add_argument("--conversations", type=Path, default=CONVERSATIONS)
    parser.add_argument(
        "--database-url",
        default=None,
        help="the database to clone for the run (default: the app's, CHIHOZHWA_DATABASE_URL)",
    )
    parser.add_argument("--keep", action="store_true", help="keep the run's database")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--rerank", type=data_path, default="data/models/ms-marco-MiniLM-L6-v2")
    return parser.parse_args(argv)


def chosen(conversations: list[Conversation], only: list[str]) -> list[Conversation]:
    if not only:
        return conversations
    names = {c.name for c in conversations}
    unknown = [name for name in only if name not in names]
    if unknown:
        raise SystemExit(f"No conversation named {', '.join(unknown)}.")
    return [c for c in conversations if c.name in only]


def run(args: argparse.Namespace) -> dict[str, Any]:
    from chihozhwagroup import config

    if args.out.exists():
        raise SystemExit(f"{args.out} exists: give a new folder.")
    if not args.rerank.is_dir():
        raise SystemExit(f"{args.rerank} is not a folder, so there is no reranker to load.")
    conversations = chosen(load(args.conversations), args.only)
    source = args.database_url or config.database_url()
    try:
        url = db.run_database(f"chat-regression-{args.out.name}", source_url=source)
    except Exception as error:  # noqa: BLE001 - say why, never the URL
        raise SystemExit(
            f"The run's database could not be cloned from {db.database_name(source)} "
            f"({type(error).__name__}). PostgreSQL copies a database only while nobody else "
            "is connected to it: stop the app's server first."
        ) from None
    try:
        assistant = build_assistant(args, url)
        args.out.mkdir(parents=True)
        made = provenance.record(
            args.out,
            models=provenance.model_digests([args.model], args.base_url),
            inputs={"conversations": args.conversations},
            settings=assistant.settings()
            | {
                "base_url": args.base_url,
                "cloned_from": db.database_name(source),
                "run_database": db.database_name(url),
                "run_database_note": (
                    f"The run's database was cloned from {db.database_name(source)}, the "
                    "app's own database unless --database-url named another, as it stood "
                    "when the run started; it changes as the app is used, so the hashes "
                    "here say what the run read from it."
                ),
                "only": args.only,
                "produced_by": what_produced(assistant, args, url),
            },
            base_url=args.base_url,
        )
        try:
            rows = play_all(assistant, conversations)
        finally:
            assistant.client.close()
        summary = {"record": made} | summarise(rows, conversations)
        write(args.out, rows, summary)
    finally:
        if not args.keep:
            db.drop_database(url)
    print(table(summary, rows))
    return summary


def main() -> None:
    args = parse()
    summary = run_rescore(args) if args.rescore is not None else run(args)
    sys.exit(0 if summary["checks_failed"] == 0 else 1)


if __name__ == "__main__":
    main()
