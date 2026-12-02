"""Measure how prompt layout changes the time to the first token.

Ollama keeps the processed prompt of the previous request and only processes a new
prompt from the first place where it differs. So a prompt with the stable text first
(instructions, policy) and the changing text last (retrieved documents, the question)
should start answering much sooner than the same text in the other order.

Run with: uv run python scripts/measure_prefix_cache.py
"""

import argparse
import json
import statistics

from chihozhwagroup.ollama import OllamaClient


def notes(tag: str, count: int) -> str:
    return "\n".join(
        f"{tag} note {i}: plan {i % 37} includes {i % 90 + 10} GB and costs "
        f"{i % 45 + 5} pounds on a {i % 24 + 1} month term."
        for i in range(count)
    )


POLICY = (
    "You are a support agent for a telecom company. Answer only from the policy below.\n\n"
    + notes("Policy", 45)
)


def retrieved(tag: str) -> str:
    return "Retrieved documents:\n" + notes(tag, 12) + "\n\nQuestion: what does plan 3 cost?"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    client = OllamaClient("qwen3:8b", num_ctx=8192, seed=7)
    rows = []

    def run(label: str, system: str, user: str) -> None:
        result = client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=20,
        )
        rows.append(
            {
                "case": label,
                "prompt_tokens": result.prompt_tokens,
                "prompt_s": round(result.prompt_s, 2),
                "first_token_s": round(result.first_token_s or 0, 2),
            }
        )

    client.chat([{"role": "user", "content": "warm up"}], max_tokens=1)
    run("cold", POLICY, retrieved("cold"))
    for i in range(args.repeats):
        run("stable text first, new documents last", POLICY, retrieved(f"A{i}"))
    for i in range(args.repeats):
        run("changing text first", f"Request {i}.\n{POLICY}", retrieved("same"))
    client.close()

    summary = {}
    for label in dict.fromkeys(row["case"] for row in rows):
        times = [row["first_token_s"] for row in rows if row["case"] == label]
        summary[label] = {
            "runs": len(times),
            "first_token_s_median": round(statistics.median(times), 2),
            "first_token_s_min": min(times),
            "first_token_s_max": max(times),
        }
    print(json.dumps({"runs": rows, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
