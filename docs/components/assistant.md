# The assistant

**Files:** [`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py),
[`src/chihozhwagroup/assembly.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/assembly.py),
[`src/chihozhwagroup/claims.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/claims.py)

## Purpose

The support agent the app serves, named Izwi in the chat. It holds a conversation. Each
step is one request to the model, held by a JSON schema to one decision (reply, search,
use an account tool, start the identity check, hand over, or decline), and code carries
the decision out and gives the model the result. Code also owns the three things the
earlier tool loop got wrong when they were left to the model: the identity check, the
confirmation of a change, and what is said about a change that is waiting.

It is built in exactly one place, `assembly.assemble`, which the chat server, the scripted
chat regression and all three evaluation runners call, so what is measured is what is
served ([decision record 16](../adr/0016-one-agent-one-harness.md)).

## How a turn flows

```mermaid
sequenceDiagram
    participant U as Customer
    participant A as Assistant.turn (code)
    participant M as qwen3:8b
    participant W as Mock customer API
    U->>A: message
    loop at most 6 steps
        A->>M: history + decision schema
        M-->>A: {"action": ...} (reply text read as it is written, sent after the checks)
        alt search
            A->>A: keyword search + reranker, results back to the model
        else tool
            A->>W: call (refused before the identity check)
            W-->>A: result, or confirmation_required + summary
        else verify_identity
            A->>U: code asks for one detail at a time
        else hand_off
            A->>W: hand-over to one of six teams
            A->>U: code-written words on what it came to
        else reply or decline
            A->>U: the model's text, ends the turn
        end
    end
    A->>A: flags by rule for the audit; every step kept as it happened
```

## The code

The one builder. Only the database differs between the server and a run:

[`src/chihozhwagroup/assembly.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/assembly.py) · `assemble`

```python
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
```

Each step's request. The reply's text is read as it is written (`on_piece`) and sent to
the customer only after the turn's checks. A step can be held to one tool's schema (after
a refused change, or when the customer says yes to a tool the last reply offered), and a
call is retried once at temperature 0.7 only after a word-for-word repeated reply:

[`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py) · `Assistant.turn`

```python
for _ in range(steps_left):
    emit("status", {"phase": "thinking"})
    tap = TextTap()
    step_started = time.perf_counter()
    held, forced = forced, None
    use_retry, vary_next = vary_next, False
    try:
        result = self.client.chat(
            chat.messages,
            max_tokens=MAX_STEP_TOKENS,
            think=False,
            response_schema=self.schema if held is None else self.tool_schema(held[0]),
            on_piece=tap.feed,
            # The single next call after a word-for-word repeat: at temperature
            # 0 the same words come back, so this one call is allowed to vary.
            temperature=RETRY_TEMPERATURE if use_retry else None,
        )
```

An account tool asked for before the identity check never reaches the API; the model is
told why, and code starts the check:

[`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py) · `Assistant.call_tool`

```python
if not chat.verified:
    body = {
        "error": "identity_check_required",
        "message": "The customer has not passed the identity check. Ask for their "
        "full name and two of: date of birth, billing postcode, a phone number on "
        "the account, then use verify_identity.",
    }
    self.tell(chat, body)
    return (
        Step("tool", request, {"status_code": None, "body": body}, "before_identity", 0),
        [],
    )
```

When to hand over is written as rules taken from the facts, to the teams that exist. One
of them is applied by code alone: three failed identity checks hand the chat to the
security team.

[`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py) · `HAND_OFF_RULES`

```python
HAND_OFF_RULES = (
    (
        (
            "the customer asks for a person, a human or an agent, including to look at or "
            "check something for them"
        ),
        "support team",
    ),
    ("the customer wants to make a complaint", "complaints team"),
    (
        (
            "the customer mentions a bereavement, serious illness, money trouble or a risk "
            "to their safety"
        ),
        "customer care team",
    ),
    (
        (
            "the customer asks a legal question, asks for the personal data held about them, "
            "or asks about a business account"
        ),
        "support team",
    ),
    ("the customer wants to cancel a service", "account team"),
    # facts/account.yaml, change-of-account-holder.
    ("the customer wants the account passed to another person", "account team"),
    # facts/billing.yaml, refunds: a support agent approves one of up to 50 pounds.
    ("the customer asks for a refund of more than 50 pounds", "billing team"),
    # facts/billing.yaml, payment-plan.
    (
        "the customer cannot pay an overdue balance and wants to spread it over months",
        "billing team",
    ),
    ("the identity check has failed 3 times", "security team"),
    ("the same step has failed twice, or a tool you need is not working", "support team"),
)
```

Every turn is flagged by rule for the admin's audit, so a reader knows where to look:

[`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py) · `FLAGS`

```python
FLAGS = {
    "change_claimed_before_done": (
        "The reply reads as saying a change was made (the tool-use tasks' pattern), and no "
        "change has been completed in this chat, in this turn or an earlier one."
    ),
    "speaks_of_internals": (
        "The reply speaks of documents, searches, tools or instructions, or sends the "
        "customer to contact Chihozhwa Group (a pattern)."
    ),
    "figure_with_nothing_looked_up": (
        "The reply states a figure or an amount, nothing was searched or looked up in this "
        "turn, and no account tool has given a result earlier in this chat. It may come from "
        "an earlier search: a place to read."
    ),
    "amount_before_bill_lookup": (
        "The reply gives an amount where a bill is spoken of, and no bill has been looked "
        "up in this chat."
    ),
    "unreadable_decision": "A step's answer was not a decision the code could read.",
    "unknown_tool": "The model asked for a tool it does not have.",
    "tool_refused": "The customer API refused a tool call.",
    "tool_before_identity": "The model asked for an account tool before the identity check.",
    "identity_failed": "An identity check failed.",
    "hand_off_refused": "A hand-over was asked for and not made.",
    "repeated_reply": "The reply is word for word one the agent already gave in this chat.",
    "fact_with_no_search": (
        "The reply states a fact about what is sold or how to get in touch (a yes or no on "
        "a product, a phone number, a web address) with no search in this chat, in this turn "
        "or an earlier one, and not one a result in this chat gave (a pattern)."
    ),
    "instructions_withdrawn": (
        "A reply repeated the agent's instructions (eight words in a row of them, or a code "
        "from them). It was withdrawn and the model asked again; a second such reply was "
        "replaced by the code's refusal."
    ),
    "fix_time_withdrawn": (
        "A reply gave a date or time for an outage's fix that no outage check in this chat "
        "gave. It was withdrawn and the model asked again; a second such reply was replaced "
        "by the code's words from the check."
    ),
    "payment_claim_withdrawn": (
        "A reply said money had moved, something had been processed or a bill was paid, "
        "which no result in this chat reports. It was withdrawn and the model asked again; a "
        "second such reply was replaced by the code's words from the bills looked up."
    ),
    "refused_change_retried": (
        "A tool that changes data refused the arguments (422). The model was given the API's "
        "error and made to call the tool once more, held to its arguments' schema."
    ),
    "offer_taken": (
        "The customer said yes to the tool the last reply offered to run, and the model was "
        "made to call it."
    ),
    "asked_for_details_itself": (
        "The model asked for identity details in its own reply, outside the check the code "
        "runs (a pattern)."
    ),
    "identity_check_left": "The identity check was left after answers that could not be read.",
    "unavailable": "The model or the customer API failed, and the turn was taken back.",
    "step_limit": f"The turn reached {MAX_STEPS} steps without an answer for the customer.",
}
```

## How to run it

The agent runs inside the chat server, the evaluation runners and the scripted regression:

```bash
uv run python -m chihozhwagroup.server serve
uv run python scripts/chat_regression.py --out data/runs/chat-regression-NAME --only roaming
```

## Settings

| Setting | Value | Where |
|---|---|---|
| Model, context | `qwen3:8b`, 12,288 tokens, no truncation | `assemble`, `NUM_CTX` |
| Thinking, temperature, seed | off, 0, 0 (one retry at 0.7 after a repeated reply) | `Assistant.turn`, `RETRY_TEMPERATURE` |
| Steps a turn | 6 | `MAX_STEPS` |
| Tokens a step | 700 | `MAX_STEP_TOKENS` |
| Pages a search | 5, from keyword search's best 50 reranked | `TOP_K`, `RERANK_DEPTH` |
| Identity check | full name and two of date of birth, billing postcode, phone; locked after 3 failures | `IDENTITY_DETAILS`, `IDENTITY_ATTEMPTS` |

## Design decisions

- [15. The agent decides each step under a schema, and code owns the identity check, confirmations and what is said about a waiting change](../adr/0015-the-agent-decides-each-step-under-a-schema-and-code-owns-the-rest.md)
- [16. One agent, one harness](../adr/0016-one-agent-one-harness.md)
- [8. The model cannot confirm a change or choose the customer](../adr/0008-the-model-cannot-confirm-a-change-or-choose-the-customer.md)

## Tests

`tests/test_conversation.py` drives the agent with a stand-in model and world, for
example `test_search_then_reply_sends_the_reply_and_records_every_step` and
`test_an_unreadable_answer_is_told_back_and_the_turn_goes_on`;
`tests/test_assembly.py` checks the one builder.

```bash
uv run pytest tests/test_conversation.py tests/test_assembly.py
```

## Limits

- The model still writes every ordinary reply. The faults closed by construction are
  closed only where code speaks.
- Two things were tried in front of the agent and removed: a keyword gate on the
  customer's message, and a separate step that labelled each message. The label step's
  off-topic route met its mark exactly at the threshold, and hand-overs were no better
  with it (record 15).
- Besides the tool-use tasks and the adversarial set (evaluation report, section 9), its
  evidence is the scripted chat regression, in-sample: 11 of 13
  conversations passed every check, one run. Its four known failing turns: it does not
  give the named-contact route when asked about someone else's account; it used a
  nickname offered for itself as the customer's name; it offered to chat about the
  weather; and it took laughter as a request to stop.
- Its run on the answering questions has not been checked. Two faults found by the
  task run: refused on another customer's line, it acted on the customer's own line in
  8 of 20 tasks; and the fix-time check withdrew the model's reply in 9 of 10 outage tasks with an
  outage, each time correct by a reading of the replies (**to regenerate** by my own reading;
  changed in `9d1df30`, not run again).
