# Server and tracing

**Files:** [`src/chihozhwagroup/server.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/server.py),
[`src/chihozhwagroup/appstore.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/appstore.py),
[`src/chihozhwagroup/tracing.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/tracing.py),
[`loadtest/locustfile.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/loadtest/locustfile.py)

## Purpose

The **chat server** is the support app's back end on `127.0.0.1:8770`, one process
holding the agent, the mock customer API in process, keyword search with the reranker,
and a recorder. Customers chat anonymously under `/api/chat/*`; a turn's status lines
and its reply come back as server-sent events, the reply once the turn's checks have
read it. Every turn, and every step inside it, is written to the `app` tables, and an
admin reads that audit through `/api/admin/*`. The web front end is a separate
repository over these routes
([decision record 19](../adr/0019-the-web-app-is-a-separate-front-end-over-the-chat-server.md)).

**Tracing** records a task run's turns as OpenTelemetry spans (each turn with its model
calls, searches, tool calls and identity-check steps), with personal details removed
before any span leaves the process.

## How a message flows

```mermaid
sequenceDiagram
    participant B as Browser (chihozhwagroup-web)
    participant S as server.py
    participant A as Assistant (worker thread)
    participant DB as PostgreSQL app schema
    B->>S: POST /api/chat/sessions/{id}/messages
    S->>S: one turn at a time per chat (lock)
    S->>A: assistant.turn(chat, text, emit)
    A-->>S: emit("status"), emit("token") as the reply is written
    S-->>B: server-sent events: status, token, ...
    A->>DB: save_turn: the turn and every step, as sent and received
    S-->>B: done (reply, action, hand-over, changes waiting) or error
    B->>S: POST .../confirmations/{cid} (the customer's buttons)
    S->>A: assistant.decide(chat, cid, approve)
```

## The code

The model works on a thread; its events are passed to the response stream through a
queue, so the customer sees words as they are written:

[`src/chihozhwagroup/server.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/server.py) · `send`

```python
loop.run_in_executor(None, run)

async def events() -> AsyncIterator[str]:
    while (item := await queue.get()) is not None:
        yield sse(*item)

return StreamingResponse(
    events(),
    media_type="text/event-stream",
    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
)
```

[`src/chihozhwagroup/server.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/server.py) · `sse`

```python
def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
```

Only requests addressed to this machine by name are answered:

[`src/chihozhwagroup/server.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/server.py) · `create_app`

```python
if hosts is not None:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))
```

Every trace exporter sits behind the redactor, whether it writes a file or sends to a
viewer:

[`src/chihozhwagroup/tracing.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/tracing.py) · `provider`

```python
def provider(
    redactor: Redactor, path: Path | None = None, otlp_endpoint: str | None = None
) -> TracerProvider:
    """A tracer provider whose every exporter is behind the redactor.

    `otlp_endpoint` is for a viewer on this machine, for example Phoenix at
    http://localhost:6006/v1/traces.
    """
    made = TracerProvider()
    if path is not None:
        made.add_span_processor(
            SimpleSpanProcessor(RedactingExporter(JsonlExporter(path), redactor))
        )
    if otlp_endpoint is not None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        made.add_span_processor(
            SimpleSpanProcessor(
                RedactingExporter(OTLPSpanExporter(endpoint=otlp_endpoint), redactor)
            )
        )
    return made
```

[`src/chihozhwagroup/tracing.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/tracing.py) · `RedactingExporter.export`

```python
def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
    return self.inner.export([self._copy(span) for span in spans])
```

## How to run it

```bash
uv run python -m chihozhwagroup.server serve
uv run python -m chihozhwagroup.server create-admin --email someone@example.com
uv run python -m chihozhwagroup.tasks run --tasks data/tasks/tasks.jsonl --out data/runs/tasks --otlp http://localhost:6006/v1/traces
```

The load test runs as a process of its own against a running server; its command is at
the top of `loadtest/locustfile.py`. It was run once at `d22f212` (evaluation report,
section 10); that run supports no reply time against users, and the version rebuilt after
it (a new chat for each message) has not been run.

## Settings

| Setting | Value | Where |
|---|---|---|
| Address | `127.0.0.1:8770`, loopback only | `PORT`, `--port` |
| Allowed host names | `127.0.0.1`, `localhost` | `LOCAL_HOSTS` |
| Admin session | httpOnly cookie `cg_admin`, 12 hours, only its hash stored | `COOKIE`, `ADMIN_SESSION` |
| Admin password | argon2 hash, at least 12 characters, asked for at a prompt | `MIN_PASSWORD`, `create-admin` |
| Chats kept in memory | 500 | `MAX_CHATS` |
| Model, reranker | `qwen3:8b`; `data/models/ms-marco-MiniLM-L6-v2` | `--model`, `--rerank` |

## Design decisions

- [19. The web app is a separate front end over the chat server's routes](../adr/0019-the-web-app-is-a-separate-front-end-over-the-chat-server.md)
- [15. The agent decides each step under a schema](../adr/0015-the-agent-decides-each-step-under-a-schema-and-code-owns-the-rest.md)

## Tests

`tests/test_server.py` (for example `test_a_change_waits_for_the_customer_and_the_decision_is_recorded`
and `test_unknown_sessions_bad_input_and_other_hosts_are_refused`) and
`tests/test_tracing.py`, whose canary test
`test_no_personal_detail_of_the_canary_customer_reaches_the_trace_file` searches a trace
file for a customer's details.

```bash
uv run pytest tests/test_server.py tests/test_tracing.py
```

## Limits

- The app's audit tables keep each request and response as sent, unredacted, and the
  admin console shows the customers' details. That is acceptable only because every
  customer is invented.
- There is no rate limit on the chat and no deployment; both are out of scope for an app
  used on one machine.
- The link to a trace viewer is built and has not been tried. Redaction does not catch a
  detail the customer misspells, or one the model rewrites into another form.
