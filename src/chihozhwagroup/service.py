"""The agent as a small web service: conversations in, replies out.

It is the back end for the demo and the thing the load test drives. A conversation
belongs to one customer, who in a real deployment would come from the login. A change
the agent has asked for is shown to the customer as a pending confirmation, and only
the customer's own request to this service confirms it. The agent has no route to it.

It talks to two other processes: Ollama, and the mock customer API.

A limit, stated: opening a conversation takes a customer id on trust. There is no login
here, so the service listens on this machine only and must sit behind one before it is
exposed to anything else. The identity check inside the conversation still applies, and
three wrong guesses at it lock that customer until they pass it or are unlocked, so an
unauthenticated caller could lock a customer out.

    CHIHOZHWA_HARNESS_KEY=... uv run python -m chihozhwagroup.api --run-dir data/runs/demo
    CHIHOZHWA_HARNESS_KEY=... uv run python -m chihozhwagroup.service
"""

import argparse
import os
import secrets
import threading
import time
from dataclasses import dataclass, field

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from chihozhwagroup.agent import NUM_CTX, Agent, ApiBackend, Http
from chihozhwagroup.config import data_path
from chihozhwagroup.ollama import OllamaClient, OllamaError
from chihozhwagroup.retrieval import RETRIEVERS, Retriever, make_retriever

# The least recently used conversation is dropped when this many are open.
MAX_CONVERSATIONS = 500
UNAVAILABLE = "I'm sorry, I can't answer right now. Please try again in a moment."


class NewConversation(BaseModel):
    customer_id: str


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Decision(BaseModel):
    approve: bool


@dataclass
class Conversation:
    agent: Agent
    token: str
    pending: dict[str, str] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


def create_service(
    client: OllamaClient, retriever: Retriever, api: Http, harness_key: str
) -> FastAPI:
    app = FastAPI(title="Chihozhwa Group support agent")
    conversations: dict[str, Conversation] = {}
    opening = threading.Lock()
    key = {"X-Harness-Key": harness_key}

    def refuse(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse({"error": code, "message": message}, status_code=status)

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
            response = api.post(
                "/harness/sessions", json={"customer_id": body.customer_id}, headers=key
            )
            if response.status_code != httpx.codes.OK:
                return JSONResponse(response.json(), status_code=response.status_code)
            token = response.json()["token"]
            backend = ApiBackend(api, token)
            made = Conversation(Agent(client, backend, retriever, backend.specs()), token)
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
            for step in turn.steps:
                for call in step.calls:
                    if "confirmation" in call:
                        asked = call["confirmation"]
                        conversation.pending[asked["confirmation_id"]] = asked["summary"]
        first = next((step.first_token_s for step in turn.steps if step.first_token_s), None)
        return JSONResponse(
            {
                "reply": turn.text,
                "ended": turn.ended,
                "pending_confirmations": [
                    {"confirmation_id": cid, "summary": summary}
                    for cid, summary in conversation.pending.items()
                ],
                "model_calls": len(turn.steps),
                "first_token_s": first,
                "seconds": round(time.perf_counter() - started, 3),
            }
        )

    @app.post("/conversations/{conversation_id}/confirmations/{confirmation_id}")
    def decide(conversation_id: str, confirmation_id: str, body: Decision) -> JSONResponse:
        """The customer's own yes or no to a change. The agent cannot reach this."""
        conversation = find(conversation_id)
        if conversation is None or confirmation_id not in conversation.pending:
            return refuse(404, "confirmation_not_found", "No such pending change here.")
        response = api.post(
            f"/harness/confirmations/{confirmation_id}",
            json={"approve": body.approve},
            headers=key | {"Authorization": f"Bearer {conversation.token}"},
        )
        if response.status_code == httpx.codes.OK:
            del conversation.pending[confirmation_id]
        return JSONResponse(response.json(), status_code=response.status_code)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the support agent on this machine.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8765")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="keyword")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    harness_key = os.environ.get("CHIHOZHWA_HARNESS_KEY", "")
    if len(harness_key) < 16:
        raise SystemExit("Set CHIHOZHWA_HARNESS_KEY to the key the mock API was started with.")
    app = create_service(
        OllamaClient(args.model, num_ctx=NUM_CTX, base_url=args.base_url),
        make_retriever(args.retriever, args.kb, args.base_url),
        httpx.Client(base_url=args.api_url, timeout=30),
        harness_key,
    )
    # Loopback only: the service holds the key that confirms changes.
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
