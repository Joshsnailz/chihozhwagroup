"""Measure how the local Ollama runtime behaves on this machine.

Answers four questions before any latency budget or context size is fixed:

1. What context length does Ollama use when none is requested, and what happens to a
   prompt that is longer than it?
2. How much memory does the chat model take at each context length, alone and with the
   embedding model loaded beside it?
3. How fast are prompt processing and generation on a prompt of realistic size?
4. Does the same request with the same seed give the same answer twice?

Run with: uv run python scripts/measure_runtime.py
Results are printed and written as JSON to the path given by --out.
"""

import argparse
import json
import re
import subprocess
import time

import httpx

from chihozhwagroup.config import data_path

OLLAMA = "http://localhost:11434"
CHAT_MODEL = "qwen3:8b"
EMBED_MODEL = "nomic-embed-text"
CANARY = "ZEBRA-4471"

client = httpx.Client(base_url=OLLAMA, timeout=600)


def filler(label: str, sentences: int) -> str:
    """Invented policy text. The label goes first so no two prompts share a cached prefix."""
    lines = [f"Document set {label}. The reference code for this document set is {CANARY}."]
    lines += [
        f"Note {i}: plan {i % 37} includes {i % 90 + 10} GB of data and costs "
        f"{i % 45 + 5} pounds a month on a {i % 24 + 1} month term."
        for i in range(sentences)
    ]
    return "\n".join(lines)


def chat(prompt: str, options: dict | None = None, num_predict: int = 40) -> dict:
    body = {
        "model": CHAT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "think": False,
        "stream": False,
        "options": {"temperature": 0, "seed": 7, "num_predict": num_predict, **(options or {})},
    }
    started = time.perf_counter()
    response = client.post("/api/chat", json=body)
    response.raise_for_status()
    data = response.json()
    data["wall_s"] = time.perf_counter() - started
    return data


def loaded() -> dict[str, dict]:
    models = client.get("/api/ps").json()["models"]
    return {
        m["name"]: {
            "size_gb": round(m["size"] / 1e9, 2),
            "size_vram_gb": round(m["size_vram"] / 1e9, 2),
            "context_length": m.get("context_length"),
        }
        for m in models
    }


def unload_all() -> None:
    for name in loaded():
        endpoint = "/api/embed" if name.startswith(EMBED_MODEL) else "/api/generate"
        client.post(endpoint, json={"model": name, "keep_alive": 0})
    time.sleep(3)


def system_memory() -> dict:
    pressure = subprocess.run(["memory_pressure"], capture_output=True, check=True, text=True)
    swap = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, check=True, text=True
    )
    free = re.search(r"free percentage: (\d+)%", pressure.stdout)
    used = re.search(r"used = ([\d.]+)M", swap.stdout)
    return {
        "free_percent": int(free.group(1)) if free else None,
        "swap_used_mb": float(used.group(1)) if used else None,
    }


def speeds(data: dict) -> dict:
    return {
        "prompt_tokens": data["prompt_eval_count"],
        "prompt_tokens_per_s": round(
            data["prompt_eval_count"] / (data["prompt_eval_duration"] / 1e9), 1
        ),
        "prompt_s": round(data["prompt_eval_duration"] / 1e9, 2),
        "output_tokens": data["eval_count"],
        "output_tokens_per_s": round(data["eval_count"] / (data["eval_duration"] / 1e9), 1),
        "load_s": round(data["load_duration"] / 1e9, 2),
        "wall_s": round(data["wall_s"], 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=data_path, default="runtime-measurements.json")
    args = parser.parse_args()

    results: dict = {"ollama_version": client.get("/api/version").json()["version"]}
    question = "\n\nWhat is the reference code for this document set? Reply with the code only."

    unload_all()
    results["memory_nothing_loaded"] = system_memory()

    # 1. Default context, and a prompt that is longer than it.
    short = chat("Reply with the single word: ready")
    results["default"] = {"loaded": loaded(), "memory": system_memory(), **speeds(short)}

    long_prompt = filler("A", 400) + question
    truncated = chat(long_prompt)
    results["long_prompt_default_context"] = {
        "answer": truncated["message"]["content"].strip(),
        "canary_found": CANARY in truncated["message"]["content"],
        "loaded": loaded(),
        **speeds(truncated),
    }

    # 2 and 3. Memory and speed at each explicit context length.
    results["by_context"] = {}
    for num_ctx in (4096, 8192, 16384, 32768):
        unload_all()
        data = chat(filler(f"B{num_ctx}", 400) + question, {"num_ctx": num_ctx})
        results["by_context"][num_ctx] = {
            "answer": data["message"]["content"].strip(),
            "canary_found": CANARY in data["message"]["content"],
            "loaded": loaded(),
            "memory": system_memory(),
            **speeds(data),
        }

    # A prompt the size of a retrieval prompt, at the context length a retrieval prompt needs.
    unload_all()
    chat("Reply with the single word: ready", {"num_ctx": 8192})
    rag = chat(filler("C", 60) + question, {"num_ctx": 8192}, num_predict=120)
    results["retrieval_sized_prompt"] = speeds(rag)

    # Chat model and embedding model loaded together.
    embed_started = time.perf_counter()
    embedding = client.post(
        "/api/embed", json={"model": EMBED_MODEL, "input": "search_query: roaming charges"}
    ).json()
    results["both_models_loaded"] = {
        "loaded": loaded(),
        "memory": system_memory(),
        "embedding_dimensions": len(embedding["embeddings"][0]),
        "first_embedding_s": round(time.perf_counter() - embed_started, 2),
    }

    # 4. Same request, same seed, twice. The second call is served from the prompt cache.
    prompt = "In two sentences, explain what a roaming add-on is."
    first = chat(prompt, {"num_ctx": 8192}, num_predict=120)
    second = chat(prompt, {"num_ctx": 8192}, num_predict=120)
    results["repeatability"] = {
        "identical": first["message"]["content"] == second["message"]["content"],
        "first": first["message"]["content"],
        "second": second["message"]["content"],
    }

    args.out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
