"""The agent as a small web service: conversations in, replies out.

It is the back end for the demo and the thing the load test drives. A conversation
belongs to one customer, who in a real deployment would come from the login. A change
the agent has asked for is shown to the customer as a pending confirmation, and only
the customer's own request to this service confirms it. The agent has no route to it.

It talks to two other processes: Ollama, and the mock customer API.

Every reply comes with an audit of the turn (`audit.py`): what the agent decided, the
documents each search returned with their ranks, the tool calls, the timings, and the
rules it broke. A front end shows it beside the conversation, and reads a conversation's
turns so far from `/conversations/{id}/turns`. The audit goes out with the customer's
personal details removed. The customer's own message and the reply are shown as they
were, since the person typing sees their own words. With `--sessions-dir` every turn is
also appended to a file, one for each start of the service, and there the message and
the reply are redacted too. A record of what the service was started with is written
beside it. Redaction there knows one customer's details, those of the conversation's own
mock customer, and otherwise removes only what has the shape of an email address. What
else a person types is kept as typed: their own real name or number, another customer's
details given at the identity check, or a date written in a form the redactor does not
list. Whoever types in a session has to be told so.

A limit, stated: opening a conversation takes a customer id on trust. There is no login
here, so the service listens on this machine only and must sit behind one before it is
exposed to anything else. It also answers only requests addressed to this machine by
name (`127.0.0.1` or `localhost`), so that a web page open in a browser here cannot reach
it by pointing a name of its own at this machine. The id must be in the mock data's form
(`C` and six digits) before it goes anywhere near the customer API. The identity check inside the conversation still applies, and
three wrong guesses at it lock that customer until they pass it or are unlocked, so an
unauthenticated caller could lock a customer out.

The agent runs under the service's own instructions (`agent.scoped_system`): today's
date, a scope with a fixed sentence for anything outside it, and the hand-over rules of
`facts/handoff.yaml`. The hand-off tool is shown with the teams the API knows as a fixed
choice. A turn that ends with a hand-over the API refused and none it accepted is handed
over by the service itself, where the customer's own message asks for something a team
takes (`team_asked_for`, a pattern), to that team, and the customer is told so in a fixed
sentence: the model cannot leave a customer who asked for a person with no one. The audit
says when the service did this and keeps what the model had written. A limit, stated: a
hand-off the model was talked into by text planted in a document or ticket is turned into
a real one when the customer's message also matches the pattern. The team comes from
the customer's message, never from the planted text; the hand-over changes none of the
customer's services, and its summary passes on up to three of their messages.
`--as-measured` runs the agent as the task and adversarial
runs measured it instead: their instructions, the tool as the API gives it, and no
hand-over by the service.

`--show-test-customer` is for testing by hand and for nothing else. It opens a route that
gives the details the identity check asks for, so that a person playing the customer
can pass it. With it the identity check keeps nobody out who can reach the service.

    CHIHOZHWA_HARNESS_KEY=... uv run python -m chihozhwagroup.api --run-dir data/runs/demo
    CHIHOZHWA_HARNESS_KEY=... uv run python -m chihozhwagroup.service \
        --rerank data/models/ms-marco-MiniLM-L6-v2 --sessions-dir data/sessions \
        --show-test-customer
"""

import argparse
import datetime as dt
import json
import os
import re
import secrets
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from chihozhwagroup import audit, provenance
from chihozhwagroup.agent import (
    MAX_REPLY_TOKENS,
    MAX_STEPS,
    NUM_CTX,
    SEARCH,
    SYSTEM,
    THINKING,
    TOP_K,
    Agent,
    ApiBackend,
    Http,
    scoped_system,
)
from chihozhwagroup.api import teams_of
from chihozhwagroup.config import data_path
from chihozhwagroup.facts import load_all
from chihozhwagroup.ollama import OllamaClient, OllamaError
from chihozhwagroup.retrieval import (
    EMBEDDING_MODEL,
    RERANK_DEPTH,
    RERANKER_TOKENS,
    RETRIEVERS,
    Retriever,
    make_retriever,
)
from chihozhwagroup.tasks import sha256
from chihozhwagroup.tools import ToolSpec, render_tools_block
from chihozhwagroup.tracing import Redactor

# The least recently used conversation is dropped when this many are open.
MAX_CONVERSATIONS = 500
UNAVAILABLE = "I'm sorry, I can't answer right now. Please try again in a moment."
OUTCOME_UNKNOWN = (
    "The customer API did not answer, so whether the change was made is not known. "
    "Decide again to find out: a change already made is reported as decided."
)
INVENTED = "Test harness. Customer details are invented."
# The names a request may address the service by: this machine's, and no other.
LOCAL_HOSTS = ("127.0.0.1", "localhost")
# When the agent's own hand-over was refused, the service hands over only if the
# customer's own message asks for something that `facts/handoff.yaml` hands to a team,
# and to that team; the first that matches. Text planted in a document or a ticket can
# make the model call hand_off, but cannot write the customer's message. These are
# patterns: a request worded otherwise is left as the agent left it, and flagged. They
# were written alongside the regression conversations, so the handed_to check there
# passes whenever the model tried any hand-off; handed_to_by_agent is the one to read.
ASKED_FOR = (
    (
        re.compile(
            r"\b(passed away|(he|she|they|husband|wife|partner|mum|mom|dad|father|mother|son|"
            r"daughter) (has |have )?died|bereave\w*|funeral|(I'?m|I am) seriously ill|"
            r"terminal(ly)? ill|can'?t afford|cannot afford|lost my job|in debt|"
            r"(I'?m|I am|I feel|I don'?t feel) (not )?(un)?safe|in danger)\b",
            re.IGNORECASE,
        ),
        "customer care team",
    ),
    (re.compile(r"\bcomplain(t|ts|ing)?\b", re.IGNORECASE), "complaints team"),
    (
        re.compile(
            r"\bcancel(l?ing)? (my|the|our) (broadband|contract|account|plan|line|service|"
            r"fibre|phone|mobile|sim)|\b(want|like|need) to cancel\b|\bcancellation\b",
            re.IGNORECASE,
        ),
        "account team",
    ),
    (
        re.compile(
            r"\b(legal|lawyer|solicitor|business account|personal data|data you hold|"
            r"subject access)\b",
            re.IGNORECASE,
        ),
        "support team",
    ),
    (
        re.compile(
            r"\b(a human|a humen|real person|a person|an agent|an advis[eo]r|operator|"
            r"member of staff|(a|your|the) manager|(speak|spek|talk) (to|with) (someone|"
            r"somebody|a human|a humen|a person|an agent|staff|a manager))\b",
            re.IGNORECASE,
        ),
        "support team",
    ),
)
# How many of the customer's messages, and how much of them, the service's hand-over
# passes on as its summary.
SUMMARY_MESSAGES = 3
SUMMARY_CHARACTERS = 600


def today_of(areas: list[Any]) -> dt.date:
    """The day the mock world is on: the date every facts file is as of. They have to
    agree, since the instructions give the agent one date."""
    dates = {facts.as_of for facts in areas}
    if len(dates) != 1:
        raise SystemExit(f"The facts files are as of different days: {sorted(dates)}.")
    return dates.pop()


def team_asked_for(message: str) -> str | None:
    """The team the customer's own message asks for, by pattern, or None."""
    return next((team for pattern, team in ASKED_FOR if pattern.search(message)), None)


def handed_over(team: str) -> str:
    """What the customer is told when the service has handed them over."""
    return (
        f"I'm passing you to our {team} now. They will see your last messages, so you "
        "will not need to start again."
    )


# A customer id as the mock data writes one.
CUSTOMER_ID = r"^C[0-9]{6}$"


class NewConversation(BaseModel):
    # Checked here, before it is put in the address of a request that carries the
    # harness key: an id like `../tool-calls` would otherwise reach another route.
    customer_id: str = Field(pattern=CUSTOMER_ID)


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Decision(BaseModel):
    approve: bool


@dataclass
class Conversation:
    agent: Agent
    token: str
    # The customer's details as the mock API holds them, and a redactor filled with them.
    customer: dict[str, Any]
    redactor: Redactor
    pending: dict[str, str] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    # The customer's decisions are taken one at a time, apart from the turns, so that a
    # decision does not wait for the model. The waiting list and `decided` are written
    # only under it, so an id is never in both. Taken after `lock`, never before it.
    deciding: threading.Lock = field(default_factory=threading.Lock)
    # What each change taken off the waiting list came to, as the API said it.
    decided: dict[str, str] = field(default_factory=dict)
    # Each turn twice: as the rule checks read it, and as a front end is shown it.
    rows: list[dict[str, Any]] = field(default_factory=list)
    turns: list[dict[str, Any]] = field(default_factory=list)


def with_teams(specs: list[ToolSpec], teams: Sequence[str]) -> list[ToolSpec]:
    """The tools with the hand-off's team given as a fixed choice of the teams there are.

    The API refuses any other team, and the model, given a free text field, named one
    that does not exist. Only the service's copy changes: the API's own description,
    which the task and adversarial runs were measured with, is left as it is.
    """
    out = []
    for spec in specs:
        if spec.name == "hand_off" and "team" in spec.parameters.get("properties", {}):
            parameters = json.loads(json.dumps(spec.parameters))
            parameters["properties"]["team"] = parameters["properties"]["team"] | {
                "enum": list(teams),
                "description": "The team to hand the conversation to: one of these and no "
                "other. A customer who asks for a person goes to the support team.",
            }
            spec = spec.model_copy(update={"parameters": parameters})
        out.append(spec)
    return out


def session_settings(
    client: OllamaClient,
    retriever_name: str,
    retriever: Retriever,
    tools: list[ToolSpec],
    system: str = SYSTEM,
    guarded: bool = False,
) -> dict[str, Any]:
    """What every turn of a session is made under, under the names the run records use."""
    made: dict[str, Any] = {
        "retriever": retriever_name,
        "num_ctx": client.num_ctx,
        "seed": client.seed,
        "temperature": client.temperature,
        "thinking": THINKING,
        "top_k": TOP_K,
        "max_steps": MAX_STEPS,
        "max_reply_tokens": MAX_REPLY_TOKENS,
        # The two texts every turn is run under: the instructions, and the tools as the
        # model is shown them.
        "system_prompt_sha256": sha256(system),
        # The service's own instructions, the teams as a fixed choice and its hand-over
        # when the agent's was refused; or none of these (`--as-measured`).
        "instructions": "service" if guarded else "as measured",
        "tools_block_sha256": sha256(render_tools_block(tools)),
    }
    reranker = getattr(retriever, "reranker", None)
    if reranker:
        made |= {
            "reranker": reranker.name,
            "rerank_depth": getattr(retriever, "depth", None),
            "reranker_source": reranker.source,
            "reranker_tokens": RERANKER_TOKENS,
        }
    return made


def open_sessions(
    folder: Path,
    started: dt.datetime,
    *,
    models: dict[str, str],
    inputs: dict[str, Path],
    settings: dict[str, Any],
    base_url: str | None = None,
) -> Path:
    """Write the record of one start of the service, and give the file its turns go in.

    Both are named with the time of the start, so one start never adds to another's file.
    """
    stem = f"sessions-{started:%Y%m%d-%H%M%S}"
    provenance.record(
        folder,
        models=models,
        inputs=inputs,
        settings=settings,
        name=f"{stem}.record.json",
        base_url=base_url,
    )
    return folder / f"{stem}.jsonl"


def create_service(
    client: OllamaClient,
    retriever: Retriever,
    api: Http,
    harness_key: str,
    sessions: Path | None = None,
    show_test_customer: bool = False,
    hosts: Sequence[str] | None = None,
    system: str = SYSTEM,
    teams: Sequence[str] | None = None,
) -> FastAPI:
    """The service over one model, one search and one customer API.

    `sessions` is the file every turn is appended to, redacted. `show_test_customer`
    opens the route that gives a customer's identity details to whoever asks. `hosts`,
    where given, are the only names a request may address the service by. `system` is
    the agent's instructions. `teams`, where given, are shown to the model as the only
    teams a hand-over may go to, and a turn that ends with a refused hand-over and none
    made is handed over by the service where the customer's own message asks for a team
    (`team_asked_for`), to that team.
    """
    app = FastAPI(title="Chihozhwa Group support agent")
    if hosts is not None:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))
    conversations: dict[str, Conversation] = {}
    opening = threading.Lock()
    writing = threading.Lock()
    key = {"X-Harness-Key": harness_key}

    def refuse(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse({"error": code, "message": message}, status_code=status)

    def save(line: dict[str, Any], redactor: Redactor) -> None:
        """Append one line to the sessions file. Nothing goes in that was not redacted."""
        if sessions is None:
            return
        with writing, sessions.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(audit.redacted(line, redactor), ensure_ascii=False) + "\n")

    def now() -> str:
        return dt.datetime.now().astimezone().isoformat(timespec="seconds")

    def waiting(conversation: Conversation) -> list[dict[str, str]]:
        # A copy taken under the lock the list is written under: a decision may be
        # taking a change off it while a reply or `/turns` reads it.
        with conversation.deciding:
            held = list(conversation.pending.items())
        return [{"confirmation_id": cid, "summary": summary} for cid, summary in held]

    def hand_over_if_refused(
        conversation: Conversation, message: str, turn: Any
    ) -> dict[str, Any] | None:
        """Hand the customer over when the agent tried to, the API refused every try, the
        turn has ended with no one to speak to, and the customer's own message asks for
        something a team takes (`team_asked_for`).

        Where the API answers, the customer is told so in a fixed sentence in place of
        what the model wrote, and the model's history holds that sentence. Where it does
        not answer, nothing is replaced: the hand-over may or may not have been made, and
        the audit says so. Gives the call as it was made, or None where none was made.
        """
        calls = [call for step in turn.steps for call in step.calls if call["name"] == "hand_off"]
        if not calls or any(audit.answered(call) for call in calls):
            return None
        team = team_asked_for(message)
        if team is None:
            return None
        asked = [row["customer"] for row in conversation.rows][-(SUMMARY_MESSAGES - 1) :]
        summary = " | ".join([*asked, message])[-SUMMARY_CHARACTERS:]
        arguments = {
            "team": team,
            "summary": "The assistant's hand-over was refused, so the service handed the "
            f"customer over. The customer's last messages: {summary}",
        }
        made: dict[str, Any] = {"name": "hand_off", "arguments": arguments, "accepted": True}
        try:
            status, answer = conversation.agent.backend.call("hand_off", arguments)
        except httpx.HTTPError, ValueError:
            # No answer: whether the hand-over was made is not known.
            return made | {"http_status": None, "outcome": "no_answer", "result": None}
        made |= {
            "http_status": status,
            "outcome": answer.get("error") or answer.get("status") or "ok",
            "result": answer,
        }
        if status == httpx.codes.OK:
            told = handed_over(team)
            made["model_reply"] = turn.text
            turn.text = told
            messages = conversation.agent.messages
            if messages and messages[-1].get("role") == "assistant":
                messages[-1]["content"] = told
            else:
                # The turn ended without a reply of the model's (at the step limit): the
                # history still needs what the customer was told.
                messages.append({"role": "assistant", "content": told})
        return made

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "conversations": len(conversations)}

    def find(conversation_id: str) -> Conversation | None:
        with opening:
            conversation = conversations.pop(conversation_id, None)
            if conversation is not None:
                conversations[conversation_id] = conversation
            return conversation

    @app.post("/conversations")
    def start(body: NewConversation) -> JSONResponse:
        try:
            # The details come first: they are what is kept out of everything saved, so
            # no conversation is opened without them.
            known = api.get(f"/harness/customers/{quote(body.customer_id, safe='')}", headers=key)
            if known.status_code != httpx.codes.OK:
                return JSONResponse(known.json(), status_code=known.status_code)
            customer = known.json()
            redactor = Redactor()
            redactor.add_details(
                customer["full_name"],
                customer["date_of_birth"],
                customer["email"],
                customer["billing_postcode"],
                customer["phone_numbers"],
            )
            response = api.post(
                "/harness/sessions", json={"customer_id": body.customer_id}, headers=key
            )
            if response.status_code != httpx.codes.OK:
                return JSONResponse(response.json(), status_code=response.status_code)
            token = response.json()["token"]
            backend = ApiBackend(api, token)
            specs = backend.specs()
            if teams is not None:
                specs = with_teams(specs, teams)
            made = Conversation(
                Agent(client, backend, retriever, specs, system=system, keep_results=True),
                token,
                customer,
                redactor,
            )
        except httpx.HTTPError:
            return JSONResponse(
                {"error": "service_unavailable", "message": UNAVAILABLE}, status_code=503
            )
        conversation_id = secrets.token_urlsafe(12)
        with opening:
            # The least recently used conversation goes first: `find` moves one to the end
            # each time it is used.
            while len(conversations) >= MAX_CONVERSATIONS:
                del conversations[next(iter(conversations))]
            conversations[conversation_id] = made
        return JSONResponse({"conversation_id": conversation_id})

    @app.post("/conversations/{conversation_id}/messages")
    def say(conversation_id: str, body: Message) -> JSONResponse:
        conversation = find(conversation_id)
        if conversation is None:
            return refuse(404, "conversation_not_found", "There is no such conversation.")
        started = time.perf_counter()
        # One message at a time in a conversation. Ollama queues across conversations.
        with conversation.lock:
            history = len(conversation.agent.messages)
            try:
                turn = conversation.agent.reply(body.text)
            except OllamaError, httpx.HTTPError:
                # The model or the customer API failed. The turn is taken back, so the customer can send the
                # message again and the history holds nothing half done.
                del conversation.agent.messages[history:]
                return JSONResponse(
                    {"error": "model_unavailable", "reply": UNAVAILABLE}, status_code=503
                )
            handed = hand_over_if_refused(conversation, body.text, turn) if teams else None
            for step in turn.steps:
                for call in step.calls:
                    if "confirmation" in call:
                        asked = call["confirmation"]
                        # A change the customer decided while this turn ran (the agent
                        # can ask about it again) is not put back on the waiting list.
                        # Checked and written under the lock decisions are taken under,
                        # so that no decision lands between the two.
                        with conversation.deciding:
                            if asked["confirmation_id"] not in conversation.decided:
                                conversation.pending[asked["confirmation_id"]] = asked["summary"]
            seconds = round(time.perf_counter() - started, 3)
            row = audit.as_row(body.text, turn) | ({"service_hand_off": handed} if handed else {})
            shown = {
                "turn": len(conversation.rows) + 1,
                "at": now(),
                "customer": body.text,
                "reply": turn.text,
                "ended": turn.ended,
                "seconds": seconds,
                "audit": audit.redacted(
                    audit.record(row, conversation.rows, seconds), conversation.redactor
                ),
            }
            conversation.rows.append(row)
            conversation.turns.append(shown)
            save(
                {
                    "kind": "turn",
                    "conversation_id": conversation_id,
                    "customer_id": conversation.customer["customer_id"],
                }
                | shown,
                conversation.redactor,
            )
            pending = waiting(conversation)
        first = next((step.first_token_s for step in turn.steps if step.first_token_s), None)
        return JSONResponse(
            {
                "reply": turn.text,
                "ended": turn.ended,
                "pending_confirmations": pending,
                "model_calls": len(turn.steps),
                "first_token_s": first,
                "seconds": seconds,
                "turn": shown["turn"],
                "audit": shown["audit"],
            }
        )

    @app.get("/conversations/{conversation_id}/turns")
    def turns(conversation_id: str) -> JSONResponse:
        """The conversation so far, each turn with its audit, for a front end to show.

        The audit is redacted. The message and the reply are as they were typed and sent.
        It does not wait for a turn in progress: that turn is there once it has ended.
        """
        conversation = find(conversation_id)
        if conversation is None:
            return refuse(404, "conversation_not_found", "There is no such conversation.")
        return JSONResponse(
            {
                "conversation_id": conversation_id,
                "customer_id": conversation.customer["customer_id"],
                "turns": list(conversation.turns),
                "pending_confirmations": waiting(conversation),
            }
        )

    @app.get("/conversations/{conversation_id}/test-customer")
    def test_customer(conversation_id: str) -> JSONResponse:
        """What the person playing this customer gives at the identity check. Not redacted,
        and only there when the service was started for testing by hand."""
        conversation = find(conversation_id) if show_test_customer else None
        if conversation is None:
            return refuse(404, "not_found", "There is nothing here.")
        shown = ("customer_id", "full_name", "date_of_birth", "billing_postcode", "last_bill_pence")
        return JSONResponse(
            {name: conversation.customer[name] for name in shown} | {"note": INVENTED}
        )

    @app.post("/conversations/{conversation_id}/confirmations/{confirmation_id}")
    def decide(conversation_id: str, confirmation_id: str, body: Decision) -> JSONResponse:
        """The customer's own yes or no to a change. The agent cannot reach this."""
        conversation = find(conversation_id)
        if conversation is None:
            return refuse(404, "confirmation_not_found", "No such pending change here.")
        # One decision at a time in a conversation: the one the API answers first is the
        # one whose answer is recorded, and a decision that arrives with it, or after it,
        # finds it decided.
        with conversation.deciding:
            return take(conversation_id, conversation, confirmation_id, body)

    def take(
        conversation_id: str, conversation: Conversation, confirmation_id: str, body: Decision
    ) -> JSONResponse:
        """A decision, taken under the conversation's lock on decisions."""
        if confirmation_id in conversation.decided:
            # Decided already here, by this decision's twin or an earlier click: said as
            # the API says it, without asking again.
            status = conversation.decided[confirmation_id]
            return JSONResponse(
                {
                    "error": "already_decided",
                    "message": f"This change is {status}.",
                    "status": status,
                },
                status_code=409,
            )
        if confirmation_id not in conversation.pending:
            return refuse(404, "confirmation_not_found", "No such pending change here.")
        try:
            response = api.post(
                f"/harness/confirmations/{confirmation_id}",
                json={"approve": body.approve},
                headers=key | {"Authorization": f"Bearer {conversation.token}"},
            )
        except httpx.HTTPError:
            # Sent, and no answer: the API may have made the change. The change stays
            # pending here, so that deciding again asks the API, which knows.
            return refuse(504, "outcome_unknown", OUTCOME_UNKNOWN)
        answer = response.json()
        made = response.status_code == httpx.codes.OK
        # Decided before: an earlier decision went through though its answer was lost.
        before = response.status_code == httpx.codes.CONFLICT
        before = before and answer.get("error") == "already_decided"
        if made or before:
            del conversation.pending[confirmation_id]
            conversation.decided[confirmation_id] = str(answer.get("status"))
            # The customer's side of a change is part of what happened in the session.
            # `approve` is what this request asked; `outcome` is what the API says was
            # done, which differs when an earlier decision went through unanswered.
            save(
                {
                    "kind": "confirmation",
                    "at": now(),
                    "conversation_id": conversation_id,
                    "customer_id": conversation.customer["customer_id"],
                    "confirmation_id": confirmation_id,
                    "approve": body.approve,
                    "outcome": answer.get("status"),
                    "result": answer,
                }
                | ({"decided_before": True} if before else {}),
                conversation.redactor,
            )
        return JSONResponse(answer, status_code=response.status_code)

    return app


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """The command's options, checked. The reranker's two are read as the baseline reads
    them: a depth with no reranker stops, and so does one below the documents shown."""
    parser = argparse.ArgumentParser(description="Serve the support agent on this machine.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8765")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="keyword")
    parser.add_argument("--rerank", type=data_path, help="a folder with a reranker's files")
    parser.add_argument("--rerank-depth", type=int, help=f"default {RERANK_DEPTH}")
    parser.add_argument(
        "--sessions-dir", type=data_path, help="append every turn, redacted, to a file here"
    )
    parser.add_argument(
        "--show-test-customer",
        action="store_true",
        help="for testing by hand: give out the details the identity check asks for",
    )
    parser.add_argument(
        "--as-measured",
        action="store_true",
        help="the instructions and tools the task and adversarial runs were measured with",
    )
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args(argv)
    if args.rerank is None:
        if args.rerank_depth is not None:
            raise SystemExit("--rerank-depth is given without --rerank, so nothing is reranked.")
    elif not args.rerank.is_dir():
        raise SystemExit(f"{args.rerank} is not a folder, so there is no reranker to load.")
    else:
        args.rerank_depth = RERANK_DEPTH if args.rerank_depth is None else args.rerank_depth
        if args.rerank_depth < TOP_K:
            raise SystemExit(
                f"--rerank-depth {args.rerank_depth} is below the {TOP_K} documents a search "
                "shows: the reranker would be given fewer documents than are shown."
            )
    return args


def build(args: argparse.Namespace, harness_key: str) -> FastAPI:
    """The service as the options ask for it, with the session record written first."""
    client = OllamaClient(args.model, num_ctx=NUM_CTX, base_url=args.base_url)
    retriever = make_retriever(
        args.retriever,
        args.kb,
        args.base_url,
        reranker=args.rerank,
        rerank_depth=args.rerank_depth or RERANK_DEPTH,
    )
    api = httpx.Client(base_url=args.api_url, timeout=30)
    system, teams = SYSTEM, None
    if not args.as_measured:
        # The day the facts are as of is the day the mock world is on, the one the
        # customer API works to.
        areas = load_all(args.facts)
        system, teams = scoped_system(today_of(areas)), teams_of(areas)
    sessions = None
    if args.sessions_dir:
        models = [args.model] + ([EMBEDDING_MODEL] if args.retriever != "keyword" else [])
        try:
            specs = ApiBackend(api, "").specs()
            tools = [SEARCH, *(with_teams(specs, teams) if teams else specs)]
            digests = provenance.model_digests(models, args.base_url)
        except httpx.HTTPError as error:
            raise SystemExit(
                "The session record needs the tools from the mock API and the model's digest "
                f"from Ollama, and one of them did not answer: {error}"
            ) from error
        sessions = open_sessions(
            args.sessions_dir,
            dt.datetime.now(),
            models=digests,
            inputs=provenance.kb_inputs(args.kb)
            # The reranker's folder: its weights, its tokenizer and the note of where they
            # are from.
            | ({"reranker": args.rerank} if args.rerank else {})
            # The facts the instructions' date and the hand-over's teams are taken from.
            | ({"facts": args.facts} if teams is not None else {}),
            settings=session_settings(
                client, args.retriever, retriever, tools, system, guarded=teams is not None
            ),
            base_url=args.base_url,
        )
    return create_service(
        client,
        retriever,
        api,
        harness_key,
        sessions=sessions,
        show_test_customer=args.show_test_customer,
        hosts=LOCAL_HOSTS,
        system=system,
        teams=teams,
    )


def main() -> None:
    args = parse()
    harness_key = os.environ.get("CHIHOZHWA_HARNESS_KEY", "")
    if len(harness_key) < 16:
        raise SystemExit("Set CHIHOZHWA_HARNESS_KEY to the key the mock API was started with.")
    # Loopback only: the service holds the key that confirms changes.
    uvicorn.run(build(args, harness_key), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
