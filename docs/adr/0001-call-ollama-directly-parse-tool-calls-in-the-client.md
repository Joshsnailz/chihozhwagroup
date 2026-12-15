# 1. Call Ollama directly and parse tool calls in the client

Status: accepted, 2 December 2026. Narrowed on 11 December 2026: it still holds for
the benchmark adapter, and the agent the app serves no longer uses tool-call blocks
(record 15).

## Context

The agent runs `qwen3:8b` through Ollama on one laptop. The usual way to give a model
tools is to send a `tools` list with the request and let the server turn the model's
output into structured tool calls.

On the first real task I ran, the agent's reply came back with 31 output tokens, empty
text and no tool call. There was no error.

## What I found

Ollama 0.21.0 discards a tool call that names a tool not in the request's `tools`
list. The model had called `run_speed_test`, a tool that belongs to the customer's
phone in that benchmark, not to the agent. The server dropped the call and returned
nothing.

- Rendering the same request by hand through the Qwen3 chat template and sending it in
  raw mode returned the call in full.
- Adding `run_speed_test` to the `tools` list made the call come back normally.
- A pair of small requests reproduces it.

For an evaluation this matters more than for a product. A call to a tool that does not
exist is a model mistake I want to count. A server that hides it makes the model look
better than it is.

## Options

1. **Keep the `tools` field.** Least code. The mistake stays invisible.
2. **Raw mode for everything.** Full control, but I would own the whole chat template
   for every model I compare, and a template slip would look like a model failure.
3. **Keep `/api/chat`, leave out `tools`, write the tools block into the system prompt
   in Qwen3's published format, and parse `<tool_call>` blocks myself.**

## Decision

Option 3. The server still applies the chat template. My client reads the reply and
puts each call in one of four classes: a valid call, a call to a tool that does not
exist, a call with arguments that do not fit the tool, or a call that cannot be parsed.
All four are recorded.

No orchestration framework sits between the code and the API. Every behaviour above was
found by reading raw requests and replies, and a framework would have been one more
layer to read through.

## Consequences

- A call to a tool that does not exist reaches the scorer and counts against the model.
- I own the tools block for each model family I test. A second family means writing
  and testing its format.
- A reply with output tokens, no text and no call is a named failure in the client,
  not a silent empty turn.
- What changed later. The first agent with tools was a loop built on this parser. It
  was removed on 15 December 2026. The agent the app serves is asked for one decision
  a step under a JSON schema, so it writes no `<tool_call>` block and the server has
  nothing to discard; a decision that names a tool that does not exist is still
  counted and flagged. The parser stays in the repo for the external benchmark
  (record 12), where the model does write tool calls, and the calls to tools the agent
  does not have are counted there.
- The second half of the decision stands everywhere: the Ollama API is called
  directly, with no framework in between.

## Sources

- `uv run python scripts/repro_dropped_tool_call.py`: the controlled pair of requests.
- `uv run python scripts/compare_tool_paths.py`: both paths gave 12 of 12 on a small
  comparison, so parsing in the client lost nothing there. One run.
- Not read exactly: the original reply was 31 tokens and the hand-rendered one 17, so
  the original may have held more than the one call.
