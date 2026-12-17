"""Stand-ins for the tests of the evaluation runs: a model that answers from a script, a
search that finds one page, and the app's agent built over a scratch database."""

import json
from pathlib import Path
from typing import Any

import httpx

from chihozhwagroup import assembly
from chihozhwagroup.conversation import read_name
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import Hit

FACTS = Path(__file__).parent.parent / "facts"
MODEL = "qwen3:8b"


def model(
    decisions: list[dict | str],
    seen: list[dict] | None = None,
    repeat: bool = False,
    output_tokens: int = 40,
) -> OllamaClient:
    """An Ollama that answers each step with the next decision of the script, streamed a
    few characters at a time. With `repeat` the last decision is given again and again.

    The two questions the identity check puts to the model are answered here and take
    nothing from the script: a message shaped like a full name is one, and an answer is a
    detail when it is a name or holds a digit. A warm-up (no schema) is answered with a dot.
    """
    waiting = list(decisions)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        properties = body.get("format", {}).get("properties", {})
        answer: Any
        if "full_name" in properties:
            last = [m["content"] for m in body["messages"] if m["role"] == "user"][-1]
            name = read_name(last)
            answer = {"full_name": name}
            if "kind" in properties:
                digits = any(character.isdigit() for character in last)
                answer["kind"] = "detail" if name or digits else "unclear"
        elif "format" in body:
            answer = waiting[0] if repeat and len(waiting) == 1 else waiting.pop(0)
        else:
            answer = "."
        text = answer if isinstance(answer, str) else json.dumps(answer)
        chunks: list[dict[str, Any]] = [
            {"message": {"role": "assistant", "content": text[i : i + 7]}, "done": False}
            for i in range(0, len(text), 7)
        ]
        chunks.append(
            {
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 2000,
                "eval_count": output_tokens,
                "prompt_eval_duration": 1,
                "eval_duration": 1,
                "load_duration": 1,
            }
        )
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return OllamaClient(MODEL, num_ctx=12288, transport=httpx.MockTransport(handler))


class OnePage:
    """A search that finds the same page whatever is asked."""

    def __init__(self, path: str = "docs/plans/mobile-core.txt", text: str | None = None) -> None:
        self.path, self.text = path, text or "Mobile Core costs £16 a month."
        self.queries: list[str] = []

    def search(self, query: str, k: int = 5) -> list[Hit]:
        self.queries.append(query)
        return [Hit(self.path, self.text, 1.0)]


class NoPages:
    def search(self, query: str, k: int = 5) -> list[Hit]:
        return []


def assembled(monkeypatch: Any, url: str, client: OllamaClient, retriever: Any = None) -> Any:
    """The app's agent as `assembly.assemble` builds it over the database at `url`, with
    the stand-in model and search in place of Ollama and the database's documents."""
    monkeypatch.setattr(assembly, "OllamaClient", lambda *a, **k: client)
    monkeypatch.setattr(assembly, "make_retriever", lambda *a, **k: retriever or NoPages())
    return assembly.assemble(url, FACTS, MODEL, "http://localhost:1")


def reply(text: str) -> dict[str, str]:
    return {"action": "reply", "text": text}


def tool(name: str, **arguments: Any) -> dict[str, Any]:
    return {"action": "tool", "tool": name, "arguments": arguments}


VERIFY = {"action": "verify_identity"}
