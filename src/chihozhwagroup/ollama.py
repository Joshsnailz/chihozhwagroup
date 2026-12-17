"""A thin client for the Ollama chat API.

It does three things the bare API does not:

1. Every request states its context length and asks Ollama not to truncate. Ollama's
   default is 4,096 tokens, and by default a longer prompt is cut without an error: a
   single long message loses its start, and a long conversation loses its oldest turns.
   Here a prompt that does not fit raises `ContextOverflowError`.
2. Tool calls are rendered and parsed in the client (see `tools.py`), so a call to a
   function that does not exist is returned and classified instead of being lost.
3. Replies are streamed, so the time to the first token is measured from the client's
   side, which is what a customer would experience.
"""

import json
import time
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import BaseModel

from chihozhwagroup.tools import ToolCall, ToolSpec, add_tools_to_messages, parse_reply

DEFAULT_BASE_URL = "http://localhost:11434"


class OllamaError(RuntimeError):
    """The server returned an error or an incomplete reply."""


class ContextOverflowError(OllamaError):
    """The prompt does not fit in the context. `prompt_tokens` is None when Ollama refused
    the request before counting."""

    def __init__(self, prompt_tokens: int | None, num_ctx: int) -> None:
        used = "is longer than" if prompt_tokens is None else f"used {prompt_tokens} tokens of"
        super().__init__(
            f"The prompt {used} a {num_ctx}-token context. A truncated prompt gives an "
            "unreliable reply, so the request is rejected."
        )
        self.prompt_tokens = prompt_tokens
        self.num_ctx = num_ctx


class ChatResult(BaseModel):
    """One reply, with the model's raw text kept beside the parsed parts."""

    content: str
    text: str
    tool_calls: list[ToolCall]
    thinking: str
    prompt_tokens: int
    output_tokens: int
    done_reason: str | None
    load_s: float
    prompt_s: float
    generation_s: float
    first_token_s: float | None
    # To the first token of the reply itself. With thinking on, the first token of any
    # kind is a thinking token, and this is the later one.
    first_reply_token_s: float | None
    total_s: float

    @property
    def is_empty(self) -> bool:
        """The model stopped without writing any text or any tool call."""
        return not self.text and not self.tool_calls

    def as_message(self) -> dict[str, str]:
        """The reply as a history message, exactly as the model wrote it."""
        return {"role": "assistant", "content": self.content}


class OllamaClient:
    def __init__(
        self,
        model: str,
        *,
        num_ctx: int,
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.0,
        seed: int = 0,
        keep_alive: str = "30m",
        timeout_s: float = 600.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.seed = seed
        self.keep_alive = keep_alive
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s, transport=transport)
        # The body of the last request sent, exactly as sent, for a caller that records it.
        self.last_request: dict[str, Any] | None = None

    def close(self) -> None:
        self._http.close()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        tools: list[ToolSpec] | None = None,
        think: bool = False,
        max_tokens: int | None = None,
        response_schema: dict[str, Any] | None = None,
        seed: int | None = None,
        on_piece: Callable[[str], None] | None = None,
        temperature: float | None = None,
    ) -> ChatResult:
        """One reply. `on_piece`, where given, is called with each piece of the reply's
        text as it arrives, for a caller that streams it on."""
        tools = tools or []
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

        content: list[str] = []
        thinking: list[str] = []
        first_token_s: float | None = None
        first_reply_token_s: float | None = None
        final: dict[str, Any] | None = None
        started = time.perf_counter()

        with self._http.stream("POST", "/api/chat", json=body) as response:
            if response.status_code != httpx.codes.OK:
                response.read()
                if "exceeds the context length" in response.text:
                    raise ContextOverflowError(None, self.num_ctx)
                raise OllamaError(f"Ollama returned {response.status_code}: {response.text}")
            for line in response.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise OllamaError(chunk["error"])
                message = chunk.get("message", {})
                piece, thought = message.get("content", ""), message.get("thinking", "")
                if first_token_s is None and (piece or thought):
                    first_token_s = time.perf_counter() - started
                if first_reply_token_s is None and piece:
                    first_reply_token_s = time.perf_counter() - started
                content.append(piece)
                if on_piece is not None and piece:
                    on_piece(piece)
                thinking.append(thought or "")
                if chunk.get("done"):
                    final = chunk
        total_s = time.perf_counter() - started

        if final is None:
            raise OllamaError("The stream ended before Ollama reported it was done.")

        prompt_tokens = final.get("prompt_eval_count", 0)
        if prompt_tokens >= self.num_ctx:
            raise ContextOverflowError(prompt_tokens, self.num_ctx)

        raw = "".join(content)
        parsed = parse_reply(raw, tools)
        return ChatResult(
            content=raw,
            text=parsed.text,
            tool_calls=parsed.tool_calls,
            thinking="".join(thinking),
            prompt_tokens=prompt_tokens,
            output_tokens=final.get("eval_count", 0),
            done_reason=final.get("done_reason"),
            load_s=final.get("load_duration", 0) / 1e9,
            prompt_s=final.get("prompt_eval_duration", 0) / 1e9,
            generation_s=final.get("eval_duration", 0) / 1e9,
            first_token_s=first_token_s,
            first_reply_token_s=first_reply_token_s,
            total_s=total_s,
        )
