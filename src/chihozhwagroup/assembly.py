"""The support app's agent put together, and the record of what a run of it was made by.

The server and every evaluation run build `conversation.Assistant` here, so what is
measured is the agent the app serves: the same model settings, the mock customer API in
process, keyword search over the database's documents with the reranker, the teams, the
day and the brief from the facts. Only the database differs: the app's own for the
server, a copy of it for a run.

`produced_by` gives the hashes of what decides the agent's replies (the instructions, the
tools as the model is shown them, the decision schema, the facts, the documents the
database holds, the reranker) and the commit. A run keeps them in its record, and a run
that is resumed after any of them changed is stopped.
"""

import datetime as dt
import hashlib
import inspect
import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from fastapi.testclient import TestClient

from chihozhwagroup import api, conversation, db, provenance
from chihozhwagroup.conversation import NUM_CTX, Assistant, HttpWorld, brief, describe_tools
from chihozhwagroup.facts import load_all, today_of
from chihozhwagroup.mockdata import NOON
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import RERANK_DEPTH, Retriever, make_retriever


@dataclass
class Assembled:
    """The agent and what it was built over."""

    assistant: Assistant
    # The mock customer API in process, and the key to its routes that are not tools.
    api: TestClient
    harness_key: str
    # The search as the app has it, before anything a run puts around it.
    retriever: Retriever
    areas: list[Any]
    today: dt.date


def assemble(
    url: str, facts: Path, model: str, base_url: str, rerank: Path | None = None
) -> Assembled:
    """The agent over the database at `url`, migrated first, as the app serves it."""
    # The server module holds the staffed hours' clock; it is not needed until here.
    from chihozhwagroup.server import staffed_clock

    db.migrate(url)
    areas = load_all(facts)
    today = today_of(areas)
    harness_key = secrets.token_urlsafe(24)
    world_api = TestClient(api.create_app(url, facts, harness_key))
    world = HttpWorld(world_api, harness_key)
    # Over the documents in `kb.documents`, as seeded from the facts.
    retriever = make_retriever(
        "keyword",
        None,
        base_url,
        reranker=rerank,
        rerank_depth=RERANK_DEPTH,
        database_url=url,
    )
    client = OllamaClient(model, num_ctx=NUM_CTX, base_url=base_url, keep_alive="30m")
    assistant = Assistant(
        client,
        world,
        retriever,
        api.teams_of(areas),
        today,
        staffed=staffed_clock(areas, dt.datetime.combine(today, NOON)),
        facts_brief=brief(areas),
    )
    return Assembled(assistant, world_api, harness_key, retriever, areas, today)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def documents_hash(url: str) -> dict[str, Any]:
    """The knowledge base's documents as the database holds them (`kb.documents`, which is
    all search reads): a hash over each path with the hash of its text, in path order."""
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


def document_hashes(url: str) -> dict[str, str]:
    """The hash of each document's text as the database holds it, by the document's path."""
    engine = db.make_engine(url, schema="kb")
    try:
        with engine.connect() as connection:
            rows = connection.execute(sa.select(db.documents.c.path, db.documents.c.sha256)).all()
    finally:
        engine.dispose()
    return {str(path): str(document_hash) for path, document_hash in rows}


def agent_hashes(assistant: Assistant) -> dict[str, str]:
    """Hashes of the three texts the model is held by: the instructions, the tools as it is
    shown them, and the schema of a decision; and of the code that writes the rest of what
    the model and the customer are shown (tool results put in words, the identity
    questions, withdrawn replies and the code's own replies), which no text hash covers."""
    return {
        "conversation_code_sha256": sha256(inspect.getsource(conversation)),
        "system_prompt_sha256": sha256(assistant.system),
        "tool_descriptions_sha256": sha256(describe_tools(assistant.tools)),
        "decision_schema_sha256": sha256(json.dumps(assistant.schema, sort_keys=True)),
    }


def produced_by(assistant: Assistant, facts: Path, url: str, rerank: Path | None) -> dict[str, Any]:
    """Hashes of what decides the agent's replies. The commit is the record's to hold."""
    return agent_hashes(assistant) | {
        "facts_sha256": provenance.file_hash(facts),
        "kb_documents": documents_hash(url),
        "reranker_sha256": provenance.file_hash(rerank) if rerank else None,
    }
