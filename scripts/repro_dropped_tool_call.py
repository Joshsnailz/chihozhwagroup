"""Reproduce: Ollama returns nothing when the model calls a tool that was not declared.

Two requests that differ only in which function the system prompt tells the model to
call. One function is in the request's `tools` list and one is not.

Observed on Ollama 0.21.0 with qwen3:8b: both replies use output tokens, but the call
to the undeclared function comes back with empty content and no tool calls. The model's
output is discarded without an error, so a client cannot tell what the model tried to do.

Run with: uv run python scripts/repro_dropped_tool_call.py
"""

import json

import httpx

OLLAMA = "http://localhost:11434"
MODEL = "qwen3:8b"

DECLARED_TOOL = {
    "type": "function",
    "function": {
        "name": "check_outage",
        "description": "Check for a network outage.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


def ask(function_name: str) -> dict:
    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You are a support agent. Always respond by calling the "
                f"function named {function_name} with no arguments.",
            },
            {"role": "user", "content": "My internet is slow."},
        ],
        "tools": [DECLARED_TOOL],
        "think": False,
        "stream": False,
        "options": {"temperature": 0, "seed": 7, "num_ctx": 4096},
    }
    response = httpx.post(f"{OLLAMA}/api/chat", json=body, timeout=300)
    response.raise_for_status()
    data = response.json()
    return {
        "asked_to_call": function_name,
        "declared": function_name == DECLARED_TOOL["function"]["name"],
        "output_tokens": data["eval_count"],
        "content": data["message"].get("content", ""),
        "tool_calls": data["message"].get("tool_calls"),
    }


def main() -> None:
    results = [ask("check_outage"), ask("run_speed_test")]
    print(json.dumps(results, indent=2))
    dropped = [
        r for r in results if r["output_tokens"] > 0 and not r["content"] and not r["tool_calls"]
    ]
    print(f"\nReplies with output tokens but nothing returned: {len(dropped)} of {len(results)}")


if __name__ == "__main__":
    main()
