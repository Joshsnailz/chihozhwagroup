"""The client's own logic, against a stand-in for the Ollama server."""

import json

import httpx
import pytest

from chihozhwagroup.ollama import ContextOverflowError, OllamaClient, OllamaError
from chihozhwagroup.tools import CallStatus, ToolSpec

TOOL = ToolSpec(name="check_outage", description="Check for an outage.")


def server(chunks: list[dict], seen: list[dict] | None = None, status: int = 200):
    """A transport that records the request and streams the given chunks back."""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        body = "\n".join(json.dumps(chunk) for chunk in chunks) + "\n"
        return httpx.Response(status, content=body.encode())

    return httpx.MockTransport(handler)


def done(prompt_tokens: int = 50, output_tokens: int = 5) -> dict:
    return {
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": prompt_tokens,
        "prompt_eval_duration": 250_000_000,
        "eval_count": output_tokens,
        "eval_duration": 500_000_000,
        "load_duration": 100_000_000,
    }


def piece(text: str) -> dict:
    return {"message": {"role": "assistant", "content": text}, "done": False}


def test_request_sets_the_context_and_never_sends_the_tools_field():
    seen: list[dict] = []
    client = OllamaClient("qwen3:8b", num_ctx=8192, seed=7, transport=server([done()], seen))
    client.chat([{"role": "user", "content": "Hi"}], tools=[TOOL], max_tokens=64)
    (body,) = seen
    assert "tools" not in body
    assert body["options"] == {"num_ctx": 8192, "temperature": 0.0, "seed": 7, "num_predict": 64}
    assert body["think"] is False
    assert body["messages"][0]["role"] == "system"
    assert '"name": "check_outage"' in body["messages"][0]["content"]


def test_response_schema_is_sent_as_format():
    seen: list[dict] = []
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server([done()], seen))
    client.chat([{"role": "user", "content": "Hi"}], response_schema=schema)
    assert seen[0]["format"] == schema


def test_streamed_text_is_joined_and_timings_are_converted_to_seconds():
    chunks = [piece("Your bill "), piece("is due."), done(prompt_tokens=120, output_tokens=6)]
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server(chunks))
    result = client.chat([{"role": "user", "content": "When is my bill due?"}])
    assert result.text == "Your bill is due."
    assert result.tool_calls == []
    assert (result.prompt_tokens, result.output_tokens) == (120, 6)
    assert (result.load_s, result.prompt_s, result.generation_s) == (0.1, 0.25, 0.5)
    assert result.first_token_s is not None
    assert result.first_token_s <= result.total_s
    assert not result.is_empty


def thought(text: str) -> dict:
    return {"message": {"role": "assistant", "content": "", "thinking": text}, "done": False}


def test_the_reply_is_timed_apart_from_the_thinking_before_it():
    chunks = [thought("The plan "), thought("costs £16."), piece("It is £16."), done()]
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server(chunks))
    result = client.chat([{"role": "user", "content": "How much?"}], think=True)
    assert (result.thinking, result.text) == ("The plan costs £16.", "It is £16.")
    assert result.first_token_s is not None and result.first_reply_token_s is not None
    assert result.first_token_s <= result.first_reply_token_s <= result.total_s
    # Thinking that never reaches a reply has a first token and no first token of a reply.
    cut = [thought("The plan "), done() | {"done_reason": "length"}]
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server(cut))
    result = client.chat([{"role": "user", "content": "How much?"}], think=True)
    assert result.first_token_s is not None and result.first_reply_token_s is None
    assert (result.thinking, result.text, result.done_reason) == ("The plan ", "", "length")
    # With no thinking the two are the same token.
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server([piece("Yes."), done()]))
    result = client.chat([{"role": "user", "content": "How much?"}])
    assert result.thinking == "" and result.first_reply_token_s is not None


def test_undeclared_tool_call_is_returned_not_lost():
    chunks = [
        piece('<tool_call>\n{"name": "run_speed_test", "arguments": {}}\n</tool_call>'),
        done(),
    ]
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server(chunks))
    result = client.chat([{"role": "user", "content": "My data is slow"}], tools=[TOOL])
    (only,) = result.tool_calls
    assert only.status is CallStatus.UNKNOWN_TOOL
    assert only.name == "run_speed_test"
    assert result.as_message()["content"].startswith("<tool_call>")


def test_prompt_that_fills_the_context_is_rejected():
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server([done(prompt_tokens=4096)]))
    with pytest.raises(ContextOverflowError) as raised:
        client.chat([{"role": "user", "content": "a very long prompt"}])
    assert raised.value.prompt_tokens == 4096
    assert raised.value.num_ctx == 4096


def test_request_asks_ollama_not_to_truncate():
    seen: list[dict] = []
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server([done()], seen))
    client.chat([{"role": "user", "content": "Hi"}])
    assert seen[0]["truncate"] is False
    assert seen[0]["shift"] is False


def test_refusal_of_a_prompt_that_does_not_fit_is_a_context_overflow():
    refusal = [{"error": "the input length exceeds the context length"}]
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server(refusal, status=400))
    with pytest.raises(ContextOverflowError) as raised:
        client.chat([{"role": "user", "content": "a very long prompt"}])
    assert raised.value.prompt_tokens is None
    assert raised.value.num_ctx == 4096


def test_reply_with_no_text_and_no_call_is_flagged_empty():
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server([done(output_tokens=3)]))
    assert client.chat([{"role": "user", "content": "Hi"}]).is_empty


def test_http_error_is_raised():
    client = OllamaClient("missing", num_ctx=4096, transport=server([{"error": "no"}], status=404))
    with pytest.raises(OllamaError, match="404"):
        client.chat([{"role": "user", "content": "Hi"}])


def test_error_inside_the_stream_is_raised():
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server([{"error": "out of memory"}]))
    with pytest.raises(OllamaError, match="out of memory"):
        client.chat([{"role": "user", "content": "Hi"}])


def test_stream_that_ends_early_is_raised():
    client = OllamaClient("qwen3:8b", num_ctx=4096, transport=server([piece("Your bill")]))
    with pytest.raises(OllamaError, match="ended before"):
        client.chat([{"role": "user", "content": "Hi"}])
