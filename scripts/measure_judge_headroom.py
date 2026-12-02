"""Measure whether a candidate judge model fits on this machine, and how fast it judges.

The judge is a different model from the one being tested, and the two do not fit in
memory together. So judging is a second pass with the judge loaded alone. For each
candidate this loads it alone and records its memory use, the system memory left, and
the time for one groundedness judgement on a prompt of realistic size.

The four judgements have known answers. They only show that the model can follow the
task and the output schema. They say nothing about how good a judge it is, which is
measured later against human labels.

Run with: uv run python scripts/measure_judge_headroom.py
"""

import argparse
import json
import re
import subprocess
import time

import httpx
from pydantic import BaseModel, ValidationError

from chihozhwagroup.ollama import DEFAULT_BASE_URL, OllamaClient, OllamaError

NUM_CTX = 8192


class Verdict(BaseModel):
    supported: bool
    reason: str


RUBRIC = (
    "You are checking a customer support answer against the company's documents.\n"
    "Decide whether every factual claim in the answer is supported by the documents.\n"
    "Reply with JSON: supported is true only if all claims are supported, and reason is "
    "one sentence.\n"
)


def documents() -> str:
    return "\n".join(
        f"Document {i}: the plan called Mobile {i} includes {i * 3 + 10} GB of data and costs "
        f"{i + 5} pounds a month on a {12 if i % 2 else 24} month term. Roaming on this plan "
        f"costs {i % 4 + 2} pounds a day."
        for i in range(1, 41)
    )


# (question, answer, whether the documents support the answer)
CASES = [
    ("What does Mobile 3 cost?", "Mobile 3 costs 8 pounds a month.", True),
    ("What does Mobile 3 cost?", "Mobile 3 costs 12 pounds a month.", False),
    ("How much data is on Mobile 10?", "Mobile 10 includes 40 GB of data.", True),
    (
        "How long is the Mobile 7 contract?",
        "Mobile 7 is a 24 month contract and includes free roaming.",
        False,
    ),
]


def system_memory() -> dict:
    pressure = subprocess.run(["memory_pressure"], capture_output=True, check=True, text=True)
    swap = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, check=True, text=True
    )
    free = re.search(r"free percentage: (\d+)%", pressure.stdout)
    used = re.search(r"used = ([\d.]+)M", swap.stdout)
    return {
        "free_percent": int(free.group(1)) if free else None,
        "swap_used_gb": round(float(used.group(1)) / 1024, 2) if used else None,
    }


def unload_all(http: httpx.Client) -> None:
    for model in http.get("/api/ps").json()["models"]:
        http.post("/api/generate", json={"model": model["name"], "keep_alive": 0})
    time.sleep(5)


def measure(model: str, http: httpx.Client) -> dict:
    unload_all(http)
    before = system_memory()
    client = OllamaClient(model, num_ctx=NUM_CTX, seed=7)
    system = RUBRIC + "\nDocuments:\n" + documents()
    judgements = []
    try:
        for question, answer, expected in CASES:
            result = client.chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"Question: {question}\nAnswer: {answer}"},
                ],
                response_schema=Verdict.model_json_schema(),
                max_tokens=200,
            )
            try:
                verdict = Verdict.model_validate_json(result.text)
                outcome = "correct" if verdict.supported == expected else "wrong"
            except ValidationError:
                outcome = "invalid output"
            judgements.append(
                {
                    "outcome": outcome,
                    "prompt_tokens": result.prompt_tokens,
                    "prompt_s": round(result.prompt_s, 2),
                    "output_tokens": result.output_tokens,
                    "output_tokens_per_s": round(result.output_tokens / result.generation_s, 1)
                    if result.generation_s
                    else None,
                    "load_s": round(result.load_s, 2),
                    "total_s": round(result.total_s, 2),
                }
            )
    except OllamaError as error:
        return {"model": model, "error": str(error), "memory_before": before}
    finally:
        client.close()

    loaded = {
        m["name"]: {"size_gb": round(m["size"] / 1e9, 2), "context_length": m.get("context_length")}
        for m in http.get("/api/ps").json()["models"]
    }
    warm = [j["total_s"] for j in judgements[1:]]
    return {
        "model": model,
        "loaded": loaded,
        "memory_before": before,
        "memory_loaded": system_memory(),
        "first_judgement_s": judgements[0]["total_s"],
        "later_judgements_s": warm,
        "correct": sum(j["outcome"] == "correct" for j in judgements),
        "of": len(judgements),
        "judgements": judgements,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["qwen3:8b", "mistral-nemo:12b", "phi4:14b"])
    args = parser.parse_args()
    with httpx.Client(base_url=DEFAULT_BASE_URL, timeout=600) as http:
        results = [measure(model, http) for model in args.models]
        unload_all(http)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
