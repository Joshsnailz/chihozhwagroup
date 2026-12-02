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

Agent and simulated customer are both the one local model, and they take turns. With a
single cache slot each turn throws away the other role's processed prompt, and every
turn costs 15 to 35 seconds of prompt processing. Two slots are not enough either: when
one role sends two requests in a row (a tool call, then its follow-up), Ollama copies
that role's cache into the least recently used slot, which is the other role's. A third
slot takes that copy. So the benchmark is pointed at a second Ollama server:

    OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=3 OLLAMA_MULTIUSER_CACHE=1 ollama serve

Measured on one telecom task with the same conversation each time: 11.6 minutes with
one slot, 8.9 with two, 2.3 with three. Three slots at a 12,288-token context load as
10.8 GB.

Both roles must ask for the same context length, or Ollama reloads the model on every
turn. Three slots at 16,384 tokens need 12.6 GB, which this machine does not have, so
12,288 is the limit here.

The simulated customer is the same model, so it has the same two problems as the agent:
Ollama discards a call to a tool it was not given, and drops the oldest turns of a
conversation that no longer fits. `--user ollama_client_user` runs the benchmark's own
customer simulator through the client as well.

A conversation that outgrows the context is ended, not truncated: the side whose prompt
no longer fits stops the conversation, the benchmark scores what was done up to then,
and the message carries `context_overflow` in its raw data so these tasks can be
counted. Stopping a run at the limit is a property of this machine, and a score from
this script has to be reported with that count beside it.

It runs inside τ²-bench's environment, not this project's, so it stays compatible with
Python 3.12. From the τ²-bench checkout:

    PYTHONPATH=/path/to/chihozhwagroup/src uv run python \\
        /path/to/chihozhwagroup/scripts/run_tau2.py run --domain telecom \\
        --agent ollama_client --agent-llm qwen3:8b \\
        --agent-llm-args '{"num_ctx": 12288, "base_url": "http://localhost:11435"}' \\
        --user ollama_client_user --user-llm qwen3:8b \\
        --user-llm-args '{"num_ctx": 12288, "base_url": "http://localhost:11435"}'

`--agent ollama_client_gt` runs the benchmark's ground-truth agent the same way. All
other arguments are τ²-bench's own.
"""

import json

from tau2.agent.llm_agent import LLMAgent, LLMGTAgent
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
from tau2.user.user_simulator import UserSimulator
from tau2.user.user_simulator_base import STOP

from chihozhwagroup.ollama import DEFAULT_BASE_URL, ChatResult, ContextOverflowError, OllamaClient
from chihozhwagroup.tools import CallStatus, ToolSpec

AGENT_NAME = "ollama_client"
GT_AGENT_NAME = "ollama_client_gt"
USER_NAME = "ollama_client_user"
# Shown to the simulated customer when the model stops without writing anything. The
# benchmark cannot carry an empty message, and the turn must still count.
NO_REPLY = "(no reply)"
# The agent's last message when its prompt no longer fits in the context.
OUT_OF_CONTEXT = "I am not able to continue this conversation."


def make_client(llm: str, llm_args: dict | None) -> tuple[OllamaClient, bool]:
    settings = dict(llm_args or {})
    client = OllamaClient(
        llm.removeprefix("ollama_chat/").removeprefix("ollama/"),
        num_ctx=settings["num_ctx"],
        base_url=settings.get("base_url", DEFAULT_BASE_URL),
        temperature=settings.get("temperature", 0.0),
        seed=settings.get("seed", 0),
    )
    return client, bool(settings.get("think", False))


def split_reply(result: ChatResult) -> tuple[str, list]:
    """The reply's text and the calls that can be passed on.

    A call needs a function name to be passed on. Malformed calls have none, so their
    raw text goes to the other side as the model wrote it.
    """
    calls = [call for call in result.tool_calls if call.name is not None]
    unusable = [call for call in result.tool_calls if call.name is None]
    text = "\n".join([result.text, *(call.raw for call in unusable)]).strip()
    if not text and not calls:
        text = NO_REPLY
    return text, calls


def raw_data(result: ChatResult) -> dict:
    return {
        "content": result.content,
        # "length" means the reply ran until the context was full.
        "done_reason": result.done_reason,
        "first_token_s": result.first_token_s,
        "prompt_s": result.prompt_s,
        "rejected_calls": [
            {"name": call.name, "status": call.status.value, "problem": call.problem}
            for call in result.tool_calls
            if call.status is not CallStatus.VALID
        ],
    }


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


class ClientReplies:
    """Produces the agent's next message with the project's client.

    Mixed into τ²-bench's own agent classes, so their prompts and state handling are
    used unchanged and only the call to the model is replaced.
    """

    def _client_reply(self, message, state) -> AssistantMessage:
        if not hasattr(self, "_client"):
            self._client, self._think = make_client(self.llm, self.llm_args)
            self._specs = [ToolSpec.from_openai(tool.openai_schema) for tool in self.tools]

        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        history = [to_ollama_message(m) for m in state.system_messages + state.messages]
        try:
            result = self._client.chat(history, tools=self._specs, think=self._think)
        except ContextOverflowError:
            return AssistantMessage(
                role="assistant", content=OUT_OF_CONTEXT, raw_data={"context_overflow": True}
            )

        text, calls = split_reply(result)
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
            raw_data=raw_data(result),
        )

    def is_stop(self, message: AssistantMessage) -> bool:
        if (message.raw_data or {}).get("context_overflow"):
            return True
        return super().is_stop(message)


class OllamaClientAgent(ClientReplies, LLMAgent):
    """The benchmark's standard agent, with the model called through the client."""

    def _generate_next_message(self, message, state) -> AssistantMessage:
        return self._client_reply(message, state)


class OllamaClientGTAgent(ClientReplies, LLMGTAgent):
    """The benchmark's ground-truth agent, which is told the steps that solve the task.

    It is the benchmark's own tool for checking the simulated customer: when an agent
    that already knows the answer still fails, the customer side is a likely cause.
    """

    def generate_next_message(self, message, state):
        reply = self._client_reply(message, state)
        state.messages.append(reply)
        return reply, state


class OllamaClientUser(UserSimulator):
    """The benchmark's customer simulator, with the model called through the client.

    Its prompt, its tools and its view of the conversation are the benchmark's own.
    """

    def _generate_next_message(self, message, state) -> UserMessage:
        if not hasattr(self, "_client"):
            self._client, self._think = make_client(self.llm, self.llm_args)
            self._specs = [ToolSpec.from_openai(tool.openai_schema) for tool in self.tools or []]

        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        elif isinstance(message, ToolMessage) or message.has_content() or message.is_tool_call():
            state.messages.append(message)
        history = [to_ollama_message(m) for m in state.system_messages + state.flip_roles()]
        try:
            result = self._client.chat(history, tools=self._specs, think=self._think)
        except ContextOverflowError:
            return UserMessage(role="user", content=STOP, raw_data={"context_overflow": True})

        text, calls = split_reply(result)
        return UserMessage(
            role="user",
            content=text or None,
            tool_calls=[
                ToolCall(
                    id=f"user_call_{len(state.messages)}_{i}",
                    name=call.name,
                    arguments=call.arguments,
                    requestor="user",
                )
                for i, call in enumerate(calls)
            ]
            or None,
            usage={
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.output_tokens,
            },
            raw_data=raw_data(result),
        )


def create_ollama_client_agent(tools, domain_policy, **kwargs):
    return OllamaClientAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        additional_stop_tool_names=kwargs.get("additional_stop_tool_names", frozenset()),
    )


def create_ollama_client_gt_agent(tools, domain_policy, **kwargs):
    return OllamaClientGTAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        task=kwargs.get("task"),
    )


if __name__ == "__main__":
    registry.register_agent_factory(create_ollama_client_agent, AGENT_NAME)
    registry.register_agent_factory(
        create_ollama_client_gt_agent,
        GT_AGENT_NAME,
        task_filter=OllamaClientGTAgent.check_valid_task,
    )
    registry.register_user(OllamaClientUser, USER_NAME)
    main()
