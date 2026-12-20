# 10. The app

## Goal

The fixed question sets say what the agent does with generated questions. I also wanted to
see what it does with whatever a person types, and to read afterwards what it decided at
each step and why. That needs a chat a person can use, an audit a person can read, and the
certainty that the agent in the app is the agent the evaluation measures.

## What I did, and how

**A chat server** in the Python repository, on the loopback address only, holding the agent,
the mock customer API in process, the search with the reranker, and a recorder that writes
every turn and every step into the `app` tables: each request to the model exactly as
sent, the raw answer with its token counts and times, each search with its ranked pages,
each tool call with its arguments and answer
([Server and tracing](../components/server-and-tracing.md)). The customer chats
anonymously and becomes known only by passing the identity check inside the chat. A
reply comes back as server-sent events once the turn's checks have read it, and a
change waits for the customer's own buttons:

[`src/chihozhwagroup/server.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/server.py) · `confirm`

```python
@app.post("/api/chat/sessions/{session_id}/confirmations/{confirmation_id}")
def confirm(session_id: str, confirmation_id: str, body: Decision) -> JSONResponse:
    """The customer's own yes or no to a change. The agent has no way to this."""
    chat = chats.get(session_id)
    if chat is None:
        return refuse(404, "session_not_found", "There is no such chat.")
    known = store.confirmation(session_id, confirmation_id)
    if known is None:
        return refuse(404, "confirmation_not_found", "No such change waits here.")
    if known["decided"] is not None:
        return refuse(
            409,
            "already_decided",
            f"This change is {known['decided']}.",
            status="already_decided",
            decided=known["decided"],
        )
```

**A separate web front end** ([chihozhwagroup-web](https://github.com/Joshsnailz/chihozhwagroup-web)),
Next.js on the free TailAdmin template, which knows nothing of the agent and renders what
the server's routes return. The reply is treated as untrusted text: Markdown with raw HTML
off, no images, and links kept only when they point to the site itself
([decision record 19](../adr/0019-the-web-app-is-a-separate-front-end-over-the-chat-server.md)).

**An admin console** that shows the transcript beside the record, turn by turn, with the
decision taken and the flags raised by rule.

**One builder for the agent**, called by the server, the scripted regression and every
evaluation runner, so what is served is what is measured
([decision record 16](../adr/0016-one-agent-one-harness.md)).

```bash
uv run python -m chihozhwagroup.server serve
uv run python -m chihozhwagroup.server create-admin --email someone@example.com
```

## What was measured

Nothing about the app itself: no figure in records 19 or 16 is a measurement. What exists
is the scripted chat regression of the agent it serves (step 8), and two hand sessions on
11 December that the regression's conversations were written from. A written protocol for
open sessions with new, hand-typed input is drafted and not agreed, and no open session has
been held. The tool-use tasks and planted instructions were run against the served agent
on 18 December ([evaluation report](../eval-report.md), section 9), and so were the time to
first audio, a load test and the word error rate on Common Voice; AfriSpeech followed on
19 December (section 10). The load test as run supports no reply time
against users: each simulated user kept one chat, and its outage question started an
identity check every time. It was rebuilt and not run again.

## What went wrong

- **The first page was not good enough to judge an agent by.** Built on 10 December with a
  Python interface library (Gradio) over the service of the time, it showed replies as raw
  Markdown, needed a customer id typed to start a chat, and did not behave like a support
  chat. It was replaced on 11 December by the separate front end.
- **Typing to the agent found what the sets had not.** It gave coding help when asked, and
  when the API refused its hand-over it told the customer it could not connect them. That
  led to the filters of step 8, which were removed, and then to the rebuilt agent.
- **The app and the evaluation drifted apart, and were brought back together.** By 14
  December three things answered customers, and the evidence was on the two that were not
  served. The fix was one builder and one harness; its cost is that the task and
  adversarial results were made again on the served agent, which had been designed after
  reading the first ones.
- **What the audit shows.** The audit tables keep personal details as given, and the admin
  sees them. That is acceptable only because every customer is invented. There is no rate
  limit on the chat and no deployment; both are out of scope for an app used on one machine.
