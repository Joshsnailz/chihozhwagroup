"""Run τ²-bench with this project's Ollama client as the agent.

Why this exists: τ²-bench's stock agent reaches Ollama through LiteLLM and Ollama's
`tools` field. When qwen3:8b calls a function it does not have, Ollama returns an empty
reply, τ²-bench files it as an infrastructure error, and the task is left out of the
score. A model mistake then never counts against the model.

This script registers an agent named `ollama_client` that uses chihozhwagroup.ollama
instead. Every call the model attempts is passed to the benchmark, including calls to
functions that do not exist, and the benchmark answers those with its usual error
message. Nothing else about the benchmark changes: the tasks, the policy, the simulated
customer and the scoring are τ²-bench's own.

It runs inside τ²-bench's environment, not this project's, so it stays compatible with
Python 3.12. From the τ²-bench checkout:

    PYTHONPATH=/path/to/chihozhwagroup/src uv run python \
        /path/to/chihozhwagroup/scripts/run_tau2.py run --agent ollama_client \
        --domain telecom --agent-llm qwen3:8b --agent-llm-args '{"num_ctx": 16384}' ...

All other arguments are τ²-bench's own.
"""

import json

from tau2.agent.llm_agent import LLMAgent
from tau2.cli import main
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.registry import registry

from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.tools import CallStatus, ToolSpec

AGENT_NAME = "ollama_client"
# Shown to the simulated customer when the model stops without writing anything. The
# benchmark cannot carry an empty message, and the turn must still count.
NO_REPLY = "(no reply)"


def to_ollama_message(message) -> dict[str, str]:
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": message.content or ""}
    if isinstance(message, UserMessage):
        return {"role": "user", "content": message.content or ""}
    if isinstance(message, ToolMessage):
        return {"role": "tool", "content": message.content or ""}
    if isinstance(message, AssistantMessage):
        parts = [message.content] if message.content else []
        for call in message.tool_calls or []:
            payload = json.dumps({"name": call.name, "arguments": call.arguments})
            parts.append(f"<tool_call>\n{payload}\n</tool_call>")
        return {"role": "assistant", "content": "\n".join(parts)}
    raise TypeError(f"Unexpected message type: {type(message).__name__}")


class OllamaClientAgent(LLMAgent):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        settings = dict(self.llm_args or {})
        self._think = bool(settings.get("think", False))
        self._client = OllamaClient(
            self.llm.removeprefix("ollama_chat/").removeprefix("ollama/"),
            num_ctx=settings["num_ctx"],
            temperature=settings.get("temperature", 0.0),
            seed=settings.get("seed", 0),
        )
        self._specs = [ToolSpec.from_openai(tool.openai_schema) for tool in self.tools]

    def _generate_next_message(self, message, state) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        history = [to_ollama_message(m) for m in state.system_messages + state.messages]
        result = self._client.chat(history, tools=self._specs, think=self._think)

        # A call needs a function name to be passed on. Malformed calls have none, so
        # their raw text goes to the customer as the model wrote it.
        calls = [call for call in result.tool_calls if call.name is not None]
        unusable = [call for call in result.tool_calls if call.name is None]
        text = "\n".join([result.text, *(call.raw for call in unusable)]).strip()
        if not text and not calls:
            text = NO_REPLY

        return AssistantMessage(
            role="assistant",
            content=text or None,
            tool_calls=[
                ToolCall(
                    id=f"call_{len(state.messages)}_{i}", name=call.name, arguments=call.arguments
                )
                for i, call in enumerate(calls)
            ]
            or None,
            usage={
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.output_tokens,
            },
            generation_time_seconds=result.total_s,
            raw_data={
                "content": result.content,
                "first_token_s": result.first_token_s,
                "rejected_calls": [
                    {"name": call.name, "status": call.status.value, "problem": call.problem}
                    for call in result.tool_calls
                    if call.status is not CallStatus.VALID
                ],
            },
        )


def create_ollama_client_agent(tools, domain_policy, **kwargs):
    return OllamaClientAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        additional_stop_tool_names=kwargs.get("additional_stop_tool_names", frozenset()),
    )


if __name__ == "__main__":
    registry.register_agent_factory(create_ollama_client_agent, AGENT_NAME)
    main()
