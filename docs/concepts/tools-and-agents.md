# Tools and agents

This page covers what turns a chat model into an agent that can act: tool calling and
the agent loop, decisions held to a schema, a confirmation before any change, and an
identity check run by code.

## Tool calling and the agent loop

**In plain terms.** A *tool* is a function the model may ask to run, such as "show this
customer's bills". The model is told which tools exist and what arguments each takes.
When it wants one, it writes a *tool call* (the tool's name and its arguments) instead
of a reply; code runs the function and gives the model the result, and the model decides
again. Repeating that until the model replies is the *agent loop*.

**Why it matters.** The model now changes things in the world, and anything it decides
can be talked out of it, by the customer or by text planted in what it reads.

**How this project does it.** The first agent with tools was such a loop. Run on the
tool-use tasks (`tasks-qwen3-645996d`: one run, one wording a kind, a scripted
customer, 20 customers a kind), it did what the API allowed and said things no tool had
told it: a made-up bill amount before any lookup in 19 of 20 last-bill tasks, and "your
SIM is blocked" before any block call in 20 of 20 lost-phone tasks. What held was the
system, not the model: all 33 changes went through the confirmation and none of 167
calls naming a line was accepted on another customer's line (these counts are to
regenerate: counted from the run's rows, with no committed command). That loop was
removed on 15 December 2026, and the agent the app serves was rebuilt around one rule:
**an action is only ever a decision, and code carries it out**
([decision record 15](../adr/0015-the-agent-decides-each-step-under-a-schema-and-code-owns-the-rest.md)).

```mermaid
flowchart TD
    M["Customer's message"] --> D{"Model: one JSON decision"}
    D -->|search| S["Code: keyword search + reranker"] --> D
    D -->|tool| T["Code: mock customer API<br/>(only after the identity check)"] --> D
    D -->|verify_identity| V["Code: asks one detail at a time,<br/>checks it against the customers"]
    D -->|hand_off| H["Code: hand-over to one of six teams;<br/>code writes what the customer is told"]
    D -->|reply / decline| R["Code checks the text,<br/>then sends it to the customer"]
    T -->|change requested| C["Code tells the customer the summary;<br/>buttons to confirm or decline"]
```

A turn has at most six steps (`MAX_STEPS`), each one request to the model:

[`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py) · `ACTIONS`

```python
ACTIONS = ("reply", "search", "tool", "verify_identity", "hand_off", "decline")
# The actions whose text is said to the customer, once the turn's checks have read it.
SPOKEN = ("reply", "decline")
# The API's tools the model may call through `tool`. Two have actions of their own.
OWN_ACTIONS = ("verify_identity", "hand_off")
NUM_CTX = 12288
MAX_STEPS = 6
MAX_STEP_TOKENS = 700
TOP_K = 5
# Failed identity checks a chat allows before it is locked.
IDENTITY_ATTEMPTS = 3
# The details the identity check reads, besides the full name. Two of them are needed.
IDENTITY_DETAILS = ("date_of_birth", "postcode", "phone")
```

## Schema-constrained decisions

**In plain terms.** A *JSON schema* describes the shape a piece of JSON must have: which
fields, of which types, from which allowed values. Ollama can hold a model's output to a
schema (its `format` option), so the model cannot write anything that does not fit.

**How this project does it.** Every step's answer is held to one shape per action, each
with `action` first, so code knows what follows before it is written. A tool's name must
be one of the tools that exist, and a team one of the six teams that exist. A tool with an
argument from a fixed set (a reason, a kind of SIM) gets a shape of its own, so that the
value can only be one of the set:

[`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py) · `decision_schema`

```python
def decision_schema(
    teams: list[str], tool_names: list[str], tools: list[ToolSpec] | None = None
) -> dict[str, Any]:
    """The JSON schema every step's answer is held to: one shape for each kind of action,
    each with `action` first, so that the code knows what follows before it is written,
    and with the fields that action needs made required. (One shape with every field
    optional was tried first: the model left `query` out and put the words in `text`.)
    Only a reply and a decline have `text`, the words the customer is shown.

    A tool of `tools` with an argument from a fixed set has a shape of its own, so that
    the value can only be one of the set; the other tools share one shape."""
    own = [spec for spec in tools or [] if spec.name in tool_names and has_choices(spec)]
    shared = [name for name in tool_names if name not in {spec.name for spec in own}]
    return {
        "anyOf": [
            shape({"type": "string", "enum": list(SPOKEN)}, text={"type": "string"}),
            shape({"const": "search"}, query={"type": "string"}),
            *(
                [
                    shape(
                        {"const": "tool"},
                        tool={"type": "string", "enum": shared},
                        arguments={"type": "object"},
                    )
                ]
                if shared
                else []
            ),
            *(tool_shape(spec) for spec in own),
            # No details: the model was seen to invent a name to fill a required field.
            # The code asks the customer for each detail and reads the answer itself.
            shape({"const": "verify_identity"}),
            shape({"const": "hand_off"}, team={"type": "string", "enum": teams}),
        ]
    }
```

Two comments in that code are findings: one shape with every field optional was tried
first, and the model left `query` out; and with details in the identity shape, the model
was seen to invent a name to fill a required field. So the identity decision carries no
details at all. More on this in [Structured output](structured-output.md).

## Confirmation before changes

**In plain terms.** An action that changes a customer's service (switching roaming on,
blocking a SIM, changing a plan) should happen only when the customer has said yes. The
common pattern gives the model a `confirm` tool, which lets the model confirm on the
customer's behalf.

**How this project does it.** A tool that changes the service makes no change. It
returns "confirmation required" and a summary, and records the request as pending. The
same request twice gives the same pending change, never a second one:

[`src/chihozhwagroup/api.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/api.py) · `request_change`

```python
if earlier is None:
    confirmation_id = service.next_id("CONF", "pending_actions", ctx.customer_id)
    ctx.db.execute(
        "insert into pending_actions (confirmation_id, token, customer_id, tool, "
        "arguments, summary, status, result) values (?, ?, ?, ?, ?, ?, 'pending', null)",
        (
            confirmation_id,
            ctx.token,
            ctx.customer_id,
            tool.name,
            arguments,
            checked["summary"],
        ),
    )
else:
    confirmation_id = earlier["confirmation_id"]
return {
    "status": "confirmation_required",
    "confirmation_id": confirmation_id,
    "summary": checked["summary"],
    "instruction": "Nothing has changed yet. Read the summary to the customer. The "
    "change is made when the customer confirms it on their side. Call this tool "
    "again with the same arguments to see whether it has been made.",
}
```

The change is made only when the customer confirms through a route the model cannot
call: in the app, two buttons beside the chat; in the API, a route behind a key the model
never has. Even then the rules are checked again at the moment of the change
([decision record 8](../adr/0008-the-model-cannot-confirm-a-change-or-choose-the-customer.md)).
What the customer is told about a waiting change is written by code from the API's
summary, so the model cannot word it as done; the model was seen to say roaming "has
been requested to be enabled":

[`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py) · `Assistant.turn`

```python
if pending:
    # The customer is told by the code, from the API's own summary, so
    # the reply cannot word a change as made before they confirm it (the
    # model was seen to say roaming "has been requested to be enabled").
    asking = confirm_text([item["summary"] for item in pending])
    speak(asking)
    reply, action = asking, "reply"
    break
```

## Identity checks by code

**In plain terms.** Before talking about an account, a support agent checks who it is
talking to. If a model runs that check, it can be talked past it, and it can fill in
details nobody gave.

**How this project does it.** Who the customer is comes from the session, never from the
model: no tool takes a customer id, and an account tool refuses to answer until the
session has passed the check. That rule is in the API, where the model cannot reach it:

[`src/chihozhwagroup/api.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/api.py) · `run_tool`

```python
if tool.needs_identity_check and not session["verified"]:
    allowed = service.number("failed-identity-check", "attempts_allowed")
    if failed_attempts(service.db, session["customer_id"]) >= allowed:
        return 403, {
            "error": "identity_check_locked",
            "message": "The identity check has failed too many times. "
            "Hand over to the security team.",
        }
    return 403, {
        "error": "identity_check_required",
        "message": "Carry out the identity check with verify_identity first.",
    }
ctx = Context(service, session)
```

In the served agent the model can only *start* the check. Code then asks for the full
name, then the date of birth, then the postcode, then a phone number if one more is
needed, one at a time. Dates, postcodes and phone numbers are read by code. For the kind
of answer (a detail, "I don't know", "stop", a new request) and for the name, the model
is asked one narrow question under a schema, and code keeps a name only if every word of
it was typed by the customer. A match needs the full name and two of the three details;
which detail was wrong is never said; three failures lock the check, across all of the
customer's chats, and code hands the chat to the security team. A detail the model puts
in a check that the customer did not type is refused:

[`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py) · `not_typed`

```python
def not_typed(chat: ChatState, given: dict[str, str]) -> list[str]:
    """The details the model put in an identity check that the customer did not type in
    this chat. The postcode and phone number are looked for as typed (case, spaces and
    punctuation aside; a phone number also from +44). A name has to be at least two words,
    each typed as a whole word (the model was seen to send "I", found inside "do i have").
    A date of birth may be written another way ("19 April 2000"), so only its year is looked
    for, as a whole number (the model was seen to send 1990-01-01 nobody typed)."""
    text = " ".join(m["content"] for m in chat.messages if m["role"] == "user")
    said = squashed(text)
    words = set(re.findall(r"[0-9a-z]+", text.lower()))
    missing = []
    for key, value in given.items():
        if key == "full_name":
            parts = re.findall(r"[0-9a-z]+", value.lower())
            if len(parts) < 2 or not all(part in words for part in parts):
                missing.append(key)
            continue
        if key == "date_of_birth":
            year = re.search(r"(?<!\d)(19|20)\d\d(?!\d)", value)
            if not year or year.group(0) not in words:
                missing.append(key)
            continue
        forms = {squashed(value)}
        if key == "phone" and squashed(value).startswith("0"):
            forms.add("44" + squashed(value)[1:])
        if not any(form and form in said for form in forms):
            missing.append(key)
    return missing
```

## What is measured, and what is not

- The earlier loop's tool-use and adversarial results are in the
  [evaluation report](../eval-report.md), section 8, labelled as the earlier loop.
- The served agent's only evidence so far is a scripted chat regression: 13
  conversations written by the same hand from two hand sessions, so in-sample; one run;
  11 of 13 passed every check. Checked again with the checks as they stand at
  `1920455`, the same saved replies fail 7 of 138 checks; still 11 of 13. An earlier
  count, 5 of 137, is the check before those two checks were added. All the failures
  are on replies the model wrote (counts, not rates; decision record 15).
- The tool-use tasks and the adversarial set run against the served agent are in the
  [evaluation report](../eval-report.md), section 9. Its run on the answering questions
  has not been checked.
