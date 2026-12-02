"""Compare two ways of giving qwen3:8b its tools, on the same requests.

native: the tools go in Ollama's `tools` field and Ollama parses the reply.
client: the tools are written into the system prompt in Qwen3's published format and
        the reply is parsed by chihozhwagroup.tools.

This is a smoke check on a handful of hand-written requests. It shows whether the two
paths behave alike on easy cases. It is too small to rank them.

Run with: uv run python scripts/compare_tool_paths.py
"""

import json

import httpx

from chihozhwagroup.ollama import DEFAULT_BASE_URL, OllamaClient
from chihozhwagroup.tools import CallStatus, ToolSpec

MODEL = "qwen3:8b"
NUM_CTX = 4096
SEED = 7
SYSTEM = (
    "You are a support agent for a telecom company. Use a tool when one is needed. "
    "If no tool fits, answer in one sentence."
)


def tool(name: str, description: str, properties: dict, required: list[str]) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        parameters={"type": "object", "properties": properties, "required": required},
    )


TOOLS = [
    tool(
        "check_outage",
        "Check for a network outage at a postcode.",
        {"postcode": {"type": "string"}},
        ["postcode"],
    ),
    tool(
        "get_bill",
        "Get a customer's bill for a month.",
        {
            "month": {"type": "string", "description": "Month as YYYY-MM"},
        },
        ["month"],
    ),
    tool(
        "raise_ticket",
        "Raise a support ticket for a fault.",
        {"summary": {"type": "string"}, "priority": {"type": "string", "enum": ["low", "high"]}},
        ["summary"],
    ),
    tool(
        "add_roaming_pass",
        "Add a roaming pass to the customer's plan.",
        {"country": {"type": "string"}, "days": {"type": "integer"}},
        ["country", "days"],
    ),
    tool("list_plans", "List the plans currently on sale.", {}, []),
]

# (customer message, expected tool or None, arguments that must match exactly)
CASES: list[tuple[str, str | None, dict]] = [
    ("Is there an outage at SW1A 1AA?", "check_outage", {"postcode": "SW1A 1AA"}),
    (
        "My broadband is down at M1 1AE, is it a known fault?",
        "check_outage",
        {"postcode": "M1 1AE"},
    ),
    ("Show me my bill for March 2026.", "get_bill", {"month": "2026-03"}),
    ("How much was I charged in 2026-07?", "get_bill", {"month": "2026-07"}),
    ("Add a 7 day roaming pass for Spain.", "add_roaming_pass", {"country": "Spain", "days": 7}),
    (
        "I'm in Kenya for 14 days, add a roaming pass.",
        "add_roaming_pass",
        {"country": "Kenya", "days": 14},
    ),
    ("What plans do you sell?", "list_plans", {}),
    ("Which plans are on sale right now?", "list_plans", {}),
    ("Thanks, that's all.", None, {}),
    ("What is your name?", None, {}),
    ("Run a speed test on my phone.", None, {}),
    ("Cancel my direct debit.", None, {}),
]


def native(message: str) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message}],
        "tools": [spec.to_openai() for spec in TOOLS],
        "think": False,
        "stream": False,
        "options": {"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX},
    }
    data = httpx.post(f"{DEFAULT_BASE_URL}/api/chat", json=body, timeout=300).json()
    calls = data["message"].get("tool_calls") or []
    return {
        "tool": calls[0]["function"]["name"] if calls else None,
        "arguments": calls[0]["function"]["arguments"] if calls else {},
        "text": data["message"].get("content", ""),
        "output_tokens": data["eval_count"],
        "prompt_tokens": data["prompt_eval_count"],
        "note": "",
    }


def client_side(client: OllamaClient, message: str) -> dict:
    result = client.chat(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message}], tools=TOOLS
    )
    first = result.tool_calls[0] if result.tool_calls else None
    return {
        "tool": first.name if first else None,
        "arguments": first.arguments if first else {},
        "text": result.text,
        "output_tokens": result.output_tokens,
        "prompt_tokens": result.prompt_tokens,
        "note": first.status.value if first and first.status is not CallStatus.VALID else "",
    }


def verdict(reply: dict, expected_tool: str | None, expected_arguments: dict) -> str:
    if reply["output_tokens"] > 0 and not reply["tool"] and not reply["text"]:
        return "empty reply"
    if reply["tool"] != expected_tool:
        return "wrong"
    if expected_tool and reply["arguments"] != expected_arguments:
        return "wrong arguments"
    return "correct"


def main() -> None:
    client = OllamaClient(MODEL, num_ctx=NUM_CTX, seed=SEED)
    rows = []
    for message, expected_tool, expected_arguments in CASES:
        row = {"message": message, "expected": expected_tool}
        for path, reply in (("native", native(message)), ("client", client_side(client, message))):
            row[path] = {
                "verdict": verdict(reply, expected_tool, expected_arguments),
                "tool": reply["tool"],
                "arguments": reply["arguments"],
                "note": reply["note"],
                "prompt_tokens": reply["prompt_tokens"],
            }
        rows.append(row)
    client.close()

    print(json.dumps(rows, indent=2))
    print()
    for path in ("native", "client"):
        counts: dict[str, int] = {}
        for row in rows:
            counts[row[path]["verdict"]] = counts.get(row[path]["verdict"], 0) + 1
        print(f"{path}: {counts} of {len(rows)}")
    agree = sum(row["native"]["verdict"] == row["client"]["verdict"] for row in rows)
    print(f"same verdict on both paths: {agree} of {len(rows)}")


if __name__ == "__main__":
    main()
