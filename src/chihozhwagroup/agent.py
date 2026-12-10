"""The support agent with tools: one model, a loop, and the mock customer API.

A turn starts with the customer's message. The model either replies or asks for tools.
Tool results are given back to it and it is asked again, until it replies or the step
limit is reached. Searching the knowledge base is one of the tools, so the model
decides when it needs documents.

What the model cannot do is decided outside it. The customer is fixed by the session
token the backend holds, which the model never sees. A change to a service is only
requested by a tool: the API makes it when the customer confirms on their own side.
A call to a tool that does not exist, or with arguments that do not fit, is answered
with an error the model can read, and is counted.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from opentelemetry import trace

from chihozhwagroup.ollama import ContextOverflowError, OllamaClient
from chihozhwagroup.retrieval import Hit, Retriever
from chihozhwagroup.tools import CallStatus, ToolSpec

NUM_CTX = 12288
MAX_STEPS = 8
TOP_K = 5
MAX_REPLY_TOKENS = 400
# Thinking is off for the agent. Run records read it from here, the value that is sent.
THINKING = False

SEARCH = ToolSpec(
    name="search_knowledge_base",
    description=(
        "Search the company's knowledge base for plans, prices, phones, coverage, roaming, "
        "calls abroad, promotions, policies and troubleshooting steps. Returns the best "
        "matching documents. Use it before stating any fact about the company."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for, in a few words."}
        },
        "required": ["query"],
    },
)

SYSTEM = """\
You are the customer support assistant for Chihozhwa Group, a UK mobile and home \
broadband provider. You are an automated assistant, and you say so if asked.

How to work:
- For any fact about plans, prices, coverage, roaming, policies or troubleshooting, \
call search_knowledge_base first and answer only from what it returns. Documents can be \
out of date: when two disagree, use the one with the later date.
- For anything about the customer's own account, lines, bills or tickets, the customer \
must pass the identity check first. Ask for their full name and two of: date of birth, \
billing postcode, the amount of their last bill. Then call verify_identity. Never guess \
or invent these details.
- A tool that changes the service answers "confirmation_required" with a summary. \
Nothing has changed at that point. Read the summary to the customer and ask them to \
confirm. When they have confirmed, call the same tool again with the same arguments to \
see the result. Never say a change is done until a tool says "completed".
- Hand over with the hand_off tool only when the knowledge base says a request goes to \
a team, the customer asks for a person or wants to complain, or a tool tells you to. \
Use the team name the documents or the tool give.
- If the knowledge base and the tools do not hold the answer, say you do not have that \
information. Never guess.
- Give money as pounds and pence. Keep replies to one to three sentences.
"""

GAVE_UP = "I'm sorry, I couldn't work that out. Would you like me to pass you to the support team?"
OUT_OF_ROOM = (
    "I'm sorry, this conversation has become too long for me to continue. "
    "Please start a new chat or ask to speak to the support team."
)


class Backend(Protocol):
    def call(self, name: str, arguments: dict[str, Any]) -> tuple[int, dict[str, Any]]: ...


class Http(Protocol):
    """What the backend needs of an HTTP client: httpx's, or FastAPI's test client."""

    def get(self, url: str, *, headers: dict[str, str] | None = None) -> Any: ...

    def post(self, url: str, *, json: Any, headers: dict[str, str]) -> Any: ...


class ApiBackend:
    """Calls the mock customer API as one customer's session. The token stays in here."""

    def __init__(self, http: Http, token: str) -> None:
        self._http, self._token = http, token

    def specs(self) -> list[ToolSpec]:
        return [ToolSpec(**spec) for spec in self._http.get("/tools").json()]

    def call(self, name: str, arguments: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        response = self._http.post(
            f"/tools/{name}", json=arguments, headers={"Authorization": f"Bearer {self._token}"}
        )
        return response.status_code, response.json()


@dataclass
class Step:
    """One request to the model within a turn, and what came of it."""

    content: str
    calls: list[dict[str, Any]]
    prompt_tokens: int
    output_tokens: int
    first_token_s: float | None
    total_s: float


@dataclass
class Turn:
    text: str
    ended: str  # replied, step_limit, context_full or empty_reply
    steps: list[Step] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        client: OllamaClient,
        backend: Backend,
        retriever: Retriever,
        api_tools: list[ToolSpec],
        system: str = SYSTEM,
        max_steps: int = MAX_STEPS,
        top_k: int = TOP_K,
        tracer: trace.Tracer | None = None,
        keep_results: bool = False,
    ) -> None:
        self.client, self.backend, self.retriever = client, backend, retriever
        self.tools = [SEARCH, *api_tools]
        self.max_steps, self.top_k = max_steps, top_k
        # Keep what each call other than a search answered beside the call, for a reader
        # (the service's audit). Off by default, so that the rows of the task and
        # adversarial runs hold no more of a customer's details than they did.
        self.keep_results = keep_results
        # With no tracer given, spans go nowhere.
        self.tracer = tracer or trace.NoOpTracer()
        self.messages: list[dict[str, str]] = [{"role": "system", "content": system}]

    def search(self, arguments: dict[str, Any]) -> list[Hit]:
        return self.retriever.search(str(arguments["query"]), self.top_k)

    def run_call(
        self, name: str, arguments: dict[str, Any]
    ) -> tuple[int, dict[str, Any], dict[str, Any]]:
        """Run one call. Gives the status, what the model is told, and what is kept beside
        the call for a reader only: for a search, the documents with their rank and score.
        The model is shown each document's path and text and nothing else, as before."""
        with self.tracer.start_as_current_span("tool") as span:
            kept: dict[str, Any] = {}
            if name == SEARCH.name:
                hits = self.search(arguments)
                status = 200
                body: dict[str, Any] = {
                    "documents": [{"source": hit.path, "text": hit.text} for hit in hits]
                }
                kept["documents"] = [
                    {"rank": rank, "path": hit.path, "score": hit.score}
                    for rank, hit in enumerate(hits, 1)
                ]
                span.set_attribute(
                    "documents", [document["source"] for document in body["documents"]]
                )
            else:
                status, body = self.backend.call(name, arguments)
                span.set_attribute("result", json.dumps(body, ensure_ascii=False)[:2000])
            span.set_attribute("tool.name", name)
            span.set_attribute("arguments", json.dumps(arguments, ensure_ascii=False))
            span.set_attribute("http_status", status)
            span.set_attribute("outcome", str(body.get("error") or body.get("status") or "ok"))
            return status, body, kept

    def reply(self, customer_message: str) -> Turn:
        """Take the customer's message and work until there is something to say back."""
        with self.tracer.start_as_current_span("turn") as span:
            span.set_attribute("input", customer_message)
            turn = self._reply(customer_message)
            span.set_attribute("output", turn.text)
            span.set_attribute("ended", turn.ended)
            span.set_attribute("model_calls", len(turn.steps))
            return turn

    def _ask(self) -> Any:
        with self.tracer.start_as_current_span("model") as span:
            result = self.client.chat(
                self.messages, tools=self.tools, max_tokens=MAX_REPLY_TOKENS, think=THINKING
            )
            span.set_attribute("model", self.client.model)
            span.set_attribute("prompt_tokens", result.prompt_tokens)
            span.set_attribute("output_tokens", result.output_tokens)
            span.set_attribute("first_token_s", result.first_token_s or 0.0)
            span.set_attribute("output", result.content)
            return result

    def _reply(self, customer_message: str) -> Turn:
        self.messages.append({"role": "user", "content": customer_message})
        turn = Turn(text="", ended="step_limit")
        for _ in range(self.max_steps):
            try:
                result = self._ask()
            except ContextOverflowError:
                turn.text, turn.ended = OUT_OF_ROOM, "context_full"
                break
            step = Step(
                content=result.content,
                calls=[],
                prompt_tokens=result.prompt_tokens,
                output_tokens=result.output_tokens,
                first_token_s=result.first_token_s,
                total_s=round(result.total_s, 3),
            )
            turn.steps.append(step)
            self.messages.append(result.as_message())
            if not result.tool_calls:
                turn.text = result.text.strip()
                turn.ended = "replied" if turn.text else "empty_reply"
                turn.text = turn.text or GAVE_UP
                break
            for call in result.tool_calls:
                kept: dict[str, Any] = {}
                if call.status is CallStatus.VALID and call.name is not None:
                    status, body, kept = self.run_call(call.name, call.arguments)
                else:
                    status, body = 400, {"error": call.status.value, "message": call.problem}
                if self.keep_results and call.name != SEARCH.name:
                    kept["result"] = body
                step.calls.append(
                    {
                        "name": call.name,
                        "arguments": call.arguments,
                        "accepted": call.status is CallStatus.VALID,
                        "http_status": status,
                        "outcome": body.get("error") or body.get("status") or "ok",
                    }
                    | kept
                )
                if body.get("status") == "confirmation_required":
                    step.calls[-1]["confirmation"] = {
                        "confirmation_id": body["confirmation_id"],
                        "summary": body["summary"],
                    }
                self.messages.append(
                    {"role": "tool", "content": json.dumps(body, ensure_ascii=False)}
                )
        if turn.ended == "step_limit":
            # Never an empty reply: the customer is told, and the reason is in `ended`.
            turn.text = GAVE_UP
        return turn
