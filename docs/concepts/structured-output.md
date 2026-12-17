# Structured output

**In plain terms.** A model writes text. Code needs data: which action, which tool, which
team, what to say. *Structured output* asks the model for JSON in a fixed shape, so code
can read the answer instead of guessing at prose. Two layers make it dependable:

- **Constrained decoding.** The server is given a JSON schema and only lets the model
  write tokens that keep the output valid against it. In Ollama this is the request's
  `format` field.
- **Validation.** Code still parses and checks what came back, because a reply can be
  cut off at the output limit, and because "valid JSON" is not the same as "a sensible
  value". *Pydantic* is the Python library the project uses to declare a shape once and
  check data against it.

**Why it matters.** A free-text reply forces a second, fuzzy step (a regular expression,
or another model) to work out what the model meant. A schema moves that ambiguity out of
the system, and a reply that still cannot be read becomes a counted failure, not a guess.

## How this project does it

### The answering pipeline: an action and a text

The baseline holds every reply to two fields: an action from three, and the words:

[`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `SCHEMA`

```python
SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "reply": {"type": "string"},
    },
    "required": ["action", "reply"],
}
```

The client passes the schema as Ollama's `format`. The reply is then parsed, and one that
cannot be read is scored as a failure with the action `none`, never retried:

[`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `answer`

```python
try:
    parsed = json.loads(result.content)
    action, reply = str(parsed["action"]), str(parsed["reply"])
except json.JSONDecodeError, KeyError, TypeError:
    return row | {"failure": "unreadable_reply"} | score(question, "none", "")
return row | {"failure": None, "reply": reply} | score(question, action, reply)
```

### The served agent: one decision a step

The agent's decision has one shape per action (the schema is on
[Tools and agents](tools-and-agents.md#schema-constrained-decisions)). The enumerations
do real work: the model cannot name a tool that does not exist or a team that does not
exist, because the schema lists the ones that do. A decision that still cannot be read is
told back to the model as an error and costs one of the turn's six steps:

[`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py) · `Assistant.read`

```python
def read(self, content: str) -> tuple[dict[str, Any] | None, str | None]:
    """The decision in a step's answer, or why there is none."""
    try:
        decision = json.loads(content)
    except ValueError:
        return None, "The answer was not JSON. Answer with one JSON decision."
    if not isinstance(decision, dict) or decision.get("action") not in ACTIONS:
        return None, "The answer had no action. Answer with one JSON decision."
    return decision, None
```

### Reading text out of JSON

The words the customer is shown are inside a JSON string. The agent reads the decision
as it streams, and once the action is known to be one the customer is shown, keeps the
`text` field's characters as they arrive, decoding JSON escapes by hand. It does not
pass them on: a reply is sent to the customer only after the turn's checks have read it
(an instruction quoted, a fix time or a payment no result gave), so a reply that is
withdrawn is never seen. The cost is that the customer sees the whole reply at once,
not word by word:

[`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py) · `TextTap.feed`

```python
def feed(self, piece: str) -> None:
    self.raw += piece
    if self.action is None:
        found = ACTION.search(self.raw)
        if found is None:
            return
        self.action = found.group(1)
    if self.action not in SPOKEN:
        return
    start = TEXT_START.search(self.raw)
    if start is None:
        return
    self.text, _ = partial_string(self.raw[start.end() :])
```

### Arguments checked where they are used

The mock customer API declares every tool's arguments once, as a Pydantic model that
forbids extra fields. The same declaration gives the HTTP route's validation and the
signature shown to the model, so the two cannot drift apart:

[`src/chihozhwagroup/api.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/api.py) · `Arguments`

```python
class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArguments(Arguments):
    pass
```

The facts files are read the same way, through strict, frozen models
([Knowledge base](../components/knowledge-base.md)), so a typo in a facts file stops the
build instead of becoming a wrong answer key.

## What it does not do

A schema guarantees the shape, not the truth. "Correct tool and arguments" was a target
of 90% of tool calls; it is **not yet computed**, because the task runs are scored by
outcome and no command gives a share of tool calls ([design](../design.md), section 11).
