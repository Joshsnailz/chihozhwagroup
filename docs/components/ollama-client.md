# Ollama client and tools

**Files:** [`src/chihozhwagroup/ollama.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/ollama.py),
[`src/chihozhwagroup/tools.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/tools.py)

## Purpose

Every request to a language model in the project goes through one small client. It does
three things the bare Ollama API does not: it states the context length on every request
and refuses a prompt that does not fit, instead of letting it be cut; it writes tools into
the prompt and parses the model's tool calls itself, so a call to a tool that does not
exist is counted rather than lost; and it streams the reply, so the time to the first
token is measured from the client's side, as a customer would feel it.

## How a request flows

```mermaid
sequenceDiagram
    participant C as Caller (pipeline, agent, rewording, judge)
    participant O as OllamaClient
    participant S as Ollama /api/chat
    C->>O: chat(messages, tools?, think, max_tokens, response_schema?)
    O->>O: add_tools_to_messages (tools block at the end of the system prompt)
    O->>S: POST body: num_ctx, truncate false, shift false, format?
    S-->>O: streamed chunks (content, thinking)
    O->>O: time first token and first reply token
    O->>O: prompt_eval_count >= num_ctx? raise ContextOverflowError
    O->>O: parse_reply: text + every tool call, classified
    O-->>C: ChatResult (raw content kept beside the parsed parts)
```

## The code

The request body. Every option that decides a reply is set explicitly:

[`src/chihozhwagroup/ollama.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/ollama.py) · `OllamaClient.chat`

```python
options: dict[str, Any] = {
    "num_ctx": self.num_ctx,
    "temperature": self.temperature if temperature is None else temperature,
    "seed": self.seed if seed is None else seed,
}
if max_tokens is not None:
    options["num_predict"] = max_tokens
# The `tools` field is left out on purpose. See tools.py.
body: dict[str, Any] = {
    "model": self.model,
    "messages": add_tools_to_messages(messages, tools),
    "think": think,
    "stream": True,
    # Without these Ollama drops the oldest turns of a long conversation, or shifts
    # the context during generation, and reports a token count below the limit.
    "truncate": False,
    "shift": False,
    "keep_alive": self.keep_alive,
    "options": options,
}
if response_schema is not None:
    body["format"] = response_schema
self.last_request = body
```

An over-long prompt is an error, never a quiet wrong answer:

[`src/chihozhwagroup/ollama.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/ollama.py) · `ContextOverflowError`

```python
class ContextOverflowError(OllamaError):
    """The prompt does not fit in the context. `prompt_tokens` is None when Ollama refused
    the request before counting."""

    def __init__(self, prompt_tokens: int | None, num_ctx: int) -> None:
        used = "is longer than" if prompt_tokens is None else f"used {prompt_tokens} tokens of"
        super().__init__(
            f"The prompt {used} a {num_ctx}-token context. A truncated prompt gives an "
            "unreliable reply, so the request is rejected."
        )
        self.prompt_tokens = prompt_tokens
        self.num_ctx = num_ctx
```

Every tool call the model attempts is returned and put in one of four classes:

[`src/chihozhwagroup/tools.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/tools.py) · `CallStatus`

```python
class CallStatus(StrEnum):
    VALID = "valid"
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    MALFORMED = "malformed"
```

A call is checked against the tool's JSON schema; a call to a tool that was not declared
keeps its name and arguments, so it can be counted:

[`src/chihozhwagroup/tools.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/tools.py) · `_classify`

```python
if name not in known:
    return ToolCall(
        name=name,
        arguments=arguments,
        status=CallStatus.UNKNOWN_TOOL,
        problem=f"{name} is not one of the declared tools",
        raw=raw,
    )

errors = sorted(
    Draft202012Validator(known[name].parameters).iter_errors(arguments),
    key=lambda error: list(error.absolute_path),
)
if errors:
    return ToolCall(
        name=name,
        arguments=arguments,
        status=CallStatus.INVALID_ARGUMENTS,
        problem="; ".join(error.message for error in errors),
        raw=raw,
    )
return ToolCall(name=name, arguments=arguments, status=CallStatus.VALID, raw=raw)
```

## How to run it

The client is a library, not a command. Two scripts show the behaviour it was built
around, and each needs Ollama running with `qwen3:8b`:

```bash
uv run python scripts/repro_dropped_tool_call.py
uv run python scripts/measure_runtime.py
```

The first reproduces Ollama returning nothing when the model calls an undeclared tool;
the second measures the default context, the silent cut, memory by context length and
generation speed.

## Settings

| Setting | Where | Value |
|---|---|---|
| `num_ctx` | Given by each caller | 8,192 for the answering pipeline, 12,288 for the served agent |
| `temperature`, `seed` | `OllamaClient` | 0 and 0 by default; the agent retries once at 0.7 after a word-for-word repeated reply |
| `keep_alive` | `OllamaClient` | `30m`: the model stays loaded between requests |
| `num_predict` | `max_tokens` | 300 for the pipeline (2,348 with thinking on), 700 a step for the agent |
| Base URL | `DEFAULT_BASE_URL` | `http://localhost:11434` |

## Design decisions

- [1. Call Ollama directly and parse tool calls in the client](../adr/0001-call-ollama-directly-parse-tool-calls-in-the-client.md)
- [2. Set the context length on every request and refuse truncation](../adr/0002-set-the-context-length-and-refuse-truncation.md)
- [3. Put stable text first so the prompt cache applies](../adr/0003-stable-text-first-for-the-prompt-cache.md)
- [4. Thinking off by default, and measured as its own change](../adr/0004-thinking-off-by-default.md)

## Tests

`tests/test_ollama_client.py` runs the client against a stand-in transport, with no
model: for example `test_request_sets_the_context_and_never_sends_the_tools_field`,
`test_undeclared_tool_call_is_returned_not_lost` and
`test_prompt_that_fills_the_context_is_rejected`. `tests/test_tools.py` checks the
tools block against Qwen3's published format and every class of call.
`tests/test_ollama_live.py` is marked `live` and calls the real model.

```bash
uv run pytest tests/test_ollama_client.py tests/test_tools.py
```

## Limits

- The tools block is written for Qwen3's template. A second model family means writing
  and testing its format.
- The agent the app serves no longer writes tool-call blocks (it answers one JSON
  decision a step), so the parser is on the external benchmark's path only.
- `ContextOverflowError` catches a prompt that fills the context; a conversation that
  fills it is ended and flagged by the caller, not shortened.
