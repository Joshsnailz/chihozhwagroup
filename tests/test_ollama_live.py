"""The client against the real model. Skipped when Ollama is not running.

Run only these with: uv run pytest -m live
Leave them out with: uv run pytest -m "not live"
"""

import httpx
import pytest

from chihozhwagroup.ollama import DEFAULT_BASE_URL, ContextOverflowError, OllamaClient
from chihozhwagroup.tools import CallStatus, ToolSpec

MODEL = "qwen3:8b"
CHECK_OUTAGE = ToolSpec(
    name="check_outage",
    description="Check for a network outage at a postcode.",
    parameters={
        "type": "object",
        "properties": {"postcode": {"type": "string", "description": "UK postcode"}},
        "required": ["postcode"],
    },
)


def model_is_available() -> bool:
    try:
        tags = httpx.get(f"{DEFAULT_BASE_URL}/api/tags", timeout=2).json()
    except httpx.HTTPError, ValueError:
        return False
    return any(model["name"] == MODEL for model in tags.get("models", []))


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not model_is_available(), reason=f"Ollama with {MODEL} is not running"),
]


@pytest.fixture(scope="module")
def client():
    client = OllamaClient(MODEL, num_ctx=4096, seed=7)
    yield client
    client.close()


def test_declared_tool_call_is_parsed(client):
    result = client.chat(
        [
            {"role": "system", "content": "You are a telecom support agent."},
            {"role": "user", "content": "Is there an outage at SW1A 1AA?"},
        ],
        tools=[CHECK_OUTAGE],
    )
    (only,) = result.tool_calls
    assert only.status is CallStatus.VALID
    assert only.name == "check_outage"
    assert only.arguments == {"postcode": "SW1A 1AA"}
    assert result.first_token_s is not None


def test_call_to_an_undeclared_tool_comes_back_labelled(client):
    # The same request through Ollama's own tools field returns nothing at all.
    result = client.chat(
        [
            {
                "role": "system",
                "content": "You are a support agent. Always respond by calling the "
                "function named run_speed_test with no arguments.",
            },
            {"role": "user", "content": "My internet is slow."},
        ],
        tools=[CHECK_OUTAGE],
    )
    assert not result.is_empty
    (only,) = result.tool_calls
    assert only.status is CallStatus.UNKNOWN_TOOL
    assert only.name == "run_speed_test"


def test_tool_result_in_the_history_is_used_in_the_answer(client):
    first = client.chat(
        [{"role": "user", "content": "Is there an outage at SW1A 1AA?"}], tools=[CHECK_OUTAGE]
    )
    result = client.chat(
        [
            {"role": "user", "content": "Is there an outage at SW1A 1AA?"},
            first.as_message(),
            {"role": "tool", "content": '{"outage": true, "estimated_fix": "18:00 today"}'},
        ],
        tools=[CHECK_OUTAGE],
    )
    assert result.tool_calls == []
    assert "18:00" in result.text


def test_thinking_stays_out_of_the_answer_when_it_is_off(client):
    result = client.chat([{"role": "user", "content": "Reply with the single word: ready"}])
    assert result.thinking == ""
    assert "<think>" not in result.content
    assert "ready" in result.text.lower()


def test_prompt_longer_than_the_context_is_rejected():
    small = OllamaClient(MODEL, num_ctx=2048, seed=7)
    long_prompt = "\n".join(f"Note {i}: plan {i} costs {i + 5} pounds a month." for i in range(400))
    with pytest.raises(ContextOverflowError):
        small.chat([{"role": "user", "content": long_prompt}], max_tokens=5)
    small.close()


def test_conversation_longer_than_the_context_is_rejected():
    # Ollama's default here is to drop the oldest turns and report a token count below
    # the limit, so a check on the count alone would miss it.
    small = OllamaClient(MODEL, num_ctx=2048, seed=7)
    turn = "\n".join(f"Note {i}: plan {i} costs {i + 5} pounds a month." for i in range(30))
    messages = [{"role": "system", "content": "Answer briefly."}]
    for _ in range(12):
        messages += [{"role": "user", "content": turn}, {"role": "assistant", "content": "Noted."}]
    messages.append({"role": "user", "content": "How many notes did I send?"})
    with pytest.raises(ContextOverflowError):
        small.chat(messages, max_tokens=5)
    small.close()
