# Local models

This page covers running an open model on your own machine: what Ollama is, what a chat
template does, why the context length matters and how a prompt can be cut without
warning, what quantisation trades, what Qwen3's thinking mode costs, and how a prompt
cache saves time.

## Local models and Ollama

**In plain terms.** A *language model* is a file of numbers (its *weights*) that, given
some text, predicts the next piece of text, one *token* at a time. A token is a word or
part of a word. An *open model* is one whose weights anyone can download and run.
*Ollama* is a program that loads such a model and serves it over a local HTTP API, so
code on the same machine can send a conversation and receive a reply.

**Why it matters.** Running locally means no data leaves the machine and nothing costs
per request. The price is that the machine's memory and speed set every limit.

**How this project does it.** The model is `qwen3:8b`, an 8-billion-parameter model from
the Qwen3 family, run by Ollama 0.21.0 on a 16 GB laptop. The project calls Ollama's
`/api/chat` route directly with `httpx`, with no orchestration framework in between
([decision record 1](../adr/0001-call-ollama-directly-parse-tool-calls-in-the-client.md)):
every behaviour on this page was found by reading raw requests and replies, and a
framework would have been one more layer to read through. The whole request is built in
one method:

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

`temperature` 0 and a fixed `seed` make a reply repeatable: the same request gives the
same reply. Every full-set result in this project is one run at temperature 0 with seed
0; where two 300-question runs sent what looks like the same request, every reply was
the same text (239 of 239), which is consistent with up to about 1.6% of replies
differing ([design](../design.md), section 15).

## Chat templates

**In plain terms.** A model does not see "messages". It sees one long string. A *chat
template* is the recipe that turns a list of messages (system, user, assistant, tool)
into that string, with special marker tokens between the parts. Each model family has its
own template, published with the model. Tools, if any, are written into the string as
well, in a format the model was trained on.

**Why it matters.** If the template is wrong, a model behaves worse and nothing says why.
And if a server applies the template and also parses the model's output for you, it can
hide what the model really wrote.

**How this project does it.** Ollama 0.21.0 discards a tool call that names a tool not in
the request's `tools` list and returns an empty reply with no error
(`scripts/repro_dropped_tool_call.py` reproduces it). In an evaluation, a call to a tool
that does not exist is a model mistake to count, so the client leaves out the `tools`
field and writes the tools block into the system prompt itself, in the format of Qwen3's
published template:

[`src/chihozhwagroup/tools.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/tools.py) · `_TOOLS_HEADER`

```python
_TOOLS_HEADER = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>"
)
_TOOLS_FOOTER = (
    "\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n'
    "</tool_call>"
)
_CLOSED_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
```

and parses every `<tool_call>` block the model writes, sorting each into one of four
classes (valid, unknown tool, invalid arguments, malformed). The details are on the
[Ollama client and tools](../components/ollama-client.md) page. The agent the app now
serves asks for one JSON decision a step instead, so it writes no `<tool_call>` block;
the parser is still used for the external benchmark.

## Context length and silent truncation

**In plain terms.** The *context* is everything the model can see at once: the
instructions, the conversation, any documents, and the reply it is writing, counted in
tokens. The *context length* (`num_ctx` in Ollama) is how many tokens the model is loaded
to hold. A longer context costs memory.

**Why it matters.** When a prompt does not fit, a server may cut it to fit and carry on.
In a support agent the start of the prompt holds the policy and the tool descriptions,
so losing it silently is the worst way to fail.

**How this project does it.** Two silent cuts were found
([decision record 2](../adr/0002-set-the-context-length-and-refuse-truncation.md)):
Ollama loads a 4,096-token context when none is asked for, and a 12,840-token prompt was
cut to 4,096 with no error; and `/api/chat` drops the oldest turns of a long
conversation and reports a token count *below* the limit. So every request states its
context length and sends `truncate: false` and `shift: false` (in the excerpt above),
which turn an over-long prompt into an error. The client also treats a full context as a
failure:

[`src/chihozhwagroup/ollama.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/ollama.py) · `OllamaClient.chat`

```python
prompt_tokens = final.get("prompt_eval_count", 0)
if prompt_tokens >= self.num_ctx:
    raise ContextOverflowError(prompt_tokens, self.num_ctx)
```

The answering runs use 8,192 tokens; the served agent and the external benchmark use
12,288. Measured on this machine (one run), `qwen3:8b` loads as 5.94 GB at 4,096 tokens,
6.55 GB at 8,192, 7.76 GB at 16,384 and 10.2 GB at 32,768.

## Quantisation

**In plain terms.** *Quantisation* stores each weight in fewer bits (for example about 4
instead of 16), so the model takes less memory and runs faster, at some cost in quality.
Names such as `Q4_K_M` describe the scheme.

**How this project does it.** `qwen3:8b` is run at `Q4_K_M`, the level every result
names. No other quantisation was compared, so the project makes no claim about what
the choice costs in quality. Every
run's record keeps the quantisation level Ollama reports and the model's digest (a hash
of the weights), so a re-pulled model is noticed
([Harness](../components/harness.md)).

## Thinking mode

**In plain terms.** Some models can write out reasoning before their reply. Qwen3 calls
this *thinking*. The customer never sees the thinking, but still waits for it.

**How this project does it.** Thinking is off by default and was measured as one of the
six planned changes ([decision record 4](../adr/0004-thinking-off-by-default.md)). The
client sends `think` with every request and times two things: the first token of any
kind, and the first token of the reply itself, because with thinking on those differ.

[`src/chihozhwagroup/ollama.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/ollama.py) · `ChatResult`

```python
first_token_s: float | None
# To the first token of the reply itself. With thinking on, the first token of any
# kind is a thinking token, and this is the later one.
first_reply_token_s: float | None
```

On Ollama 0.21.0 the output limit holds the thinking and the reply, each to the same
number, so a run that thinks gets a higher limit:

[`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `reply_limit`

```python
def reply_limit(think: bool) -> int:
    """The most tokens one request may write: the reply, and the thinking where there is any."""
    return MAX_REPLY_TOKENS + (THINKING_TOKENS if think else 0)
```

What it did, correct by rule, one run, on the development questions the system was
developed on: 2,594 of 3,400 (76.3%) against the baseline's 2,418 (71.1%), +5.2 points
(3.9 to 6.5), accepted alone under the rule. Its costs: the reply starts after a median
of 14.1 seconds (95th percentile 37.65 seconds), 32 questions got no reply after about
110 seconds, hand-off requests right fell from 23 to 14 of 24, and answerable questions
declined rose from 196 to 479 of 3,096. It was left out of the final configuration
([decision record 17](../adr/0017-the-reranker-and-the-final-configuration.md)).

## Prefix cache

**In plain terms.** Before writing anything, the model has to read the whole prompt. A
*prefix cache* keeps the processed form of the last prompt, and a new prompt that starts
with the same text only has the part after the first difference read again.

**How this project does it.** Prompts put the text that never changes first (role,
policy, tool descriptions) and the text that changes last (documents, the question)
([decision record 3](../adr/0003-stable-text-first-for-the-prompt-cache.md)). That is
why the tools block goes at the end of the system prompt:

[`src/chihozhwagroup/tools.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/tools.py) · `add_tools_to_messages`

```python
def add_tools_to_messages(
    messages: list[dict[str, str]], tools: list[ToolSpec]
) -> list[dict[str, str]]:
    """Return a copy of the messages with the tools block at the end of the system prompt.

    The block goes after the instructions so the whole system prompt stays identical
    between requests, which lets Ollama reuse its cached prefix.
    """
    if not tools:
        return list(messages)
    block = render_tools_block(tools)
    if messages and messages[0]["role"] == "system":
        system = {"role": "system", "content": messages[0]["content"] + "\n\n" + block}
        return [system, *messages[1:]]
    return [{"role": "system", "content": block}, *messages]
```

`scripts/measure_prefix_cache.py` measured it on one prompt of about 1,600 tokens: 6.81 s
cold, 1.61 s (median of 5) with the same system prompt and the changing text last, and
6.75 s with the changing text first. It was not enough. The development baseline's first
token came at 4.48 seconds at the 95th percentile against a 2-second target, the search
before it not counted: **missed**. The retrieved documents change with every question,
so the cache covers the system prompt and nothing after it.
