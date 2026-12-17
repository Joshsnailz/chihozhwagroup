"""Tool definitions and tool-call parsing for Qwen3, done in the client.

Ollama's own tool handling throws away a tool call that names a function the request
did not declare, and returns an empty reply with no error (see
scripts/repro_dropped_tool_call.py). Tool calling is what this project evaluates, so
nothing the model writes may be lost before it can be read.

The tools are therefore written into the system prompt here, in the format of Qwen3's
published chat template, and the model's `<tool_call>` blocks are parsed here. Every
call the model attempts is returned and classified, including the wrong ones.
"""

import json
import re
from enum import StrEnum
from typing import Any, Self

from jsonschema import Draft202012Validator
from pydantic import BaseModel, Field

_TOOLS_HEADER = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>"
)
_TOOLS_FOOTER = (
    "\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n'
    "</tool_call>"
)
_CLOSED_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_OPEN_TAG = "<tool_call>"


class ToolSpec(BaseModel):
    """One function the model may call. `parameters` is a JSON Schema object."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []}
    )
    # Whether a call changes the customer's data: a change to the service, made on the
    # customer's yes, or a record written (a ticket, a network refresh, a hand-over). Not
    # part of what the model is shown.
    changes_data: bool = False

    @classmethod
    def from_openai(cls, tool: dict[str, Any]) -> Self:
        """Accept the `{"type": "function", "function": {...}}` shape."""
        function = tool.get("function", tool)
        return cls(
            name=function["name"],
            description=function.get("description", ""),
            parameters=function.get("parameters")
            or {"type": "object", "properties": {}, "required": []},
        )

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class CallStatus(StrEnum):
    VALID = "valid"
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    MALFORMED = "malformed"


class ToolCall(BaseModel):
    """One call the model attempted, whether or not it can be run."""

    name: str | None
    arguments: dict[str, Any]
    status: CallStatus
    problem: str | None = None
    raw: str


class ParsedReply(BaseModel):
    """A model reply split into the text for the customer and the attempted calls."""

    text: str
    tool_calls: list[ToolCall]

    @property
    def valid_calls(self) -> list[ToolCall]:
        return [call for call in self.tool_calls if call.status is CallStatus.VALID]

    @property
    def rejected_calls(self) -> list[ToolCall]:
        return [call for call in self.tool_calls if call.status is not CallStatus.VALID]


def render_tools_block(tools: list[ToolSpec]) -> str:
    """The tools section of the system prompt, as Qwen3's published template writes it.

    Each tool is one line of JSON with a space after every comma and colon, which is
    what the template's `tojson` filter produces.
    """
    lines = "".join("\n" + json.dumps(tool.to_openai(), ensure_ascii=False) for tool in tools)
    return _TOOLS_HEADER + lines + _TOOLS_FOOTER


def add_tools_to_messages(
    messages: list[dict[str, str]], tools: list[ToolSpec]
) -> list[dict[str, str]]:
    """Return a copy of the messages with the tools block at the end of the system prompt.

    The block goes after the instructions so the whole system prompt stays identical
    between requests, which lets Ollama reuse its cached prefix.
    """
    if not tools:
        return list(messages)
    block = render_tools_block(tools)
    if messages and messages[0]["role"] == "system":
        system = {"role": "system", "content": messages[0]["content"] + "\n\n" + block}
        return [system, *messages[1:]]
    return [{"role": "system", "content": block}, *messages]


def parse_reply(content: str, tools: list[ToolSpec]) -> ParsedReply:
    """Split a reply into text and tool calls, and classify every call."""
    known = {tool.name: tool for tool in tools}
    calls = [_classify(match.group(1).strip(), known) for match in _CLOSED_CALL.finditer(content)]
    text = _CLOSED_CALL.sub("", content)

    # A tag that was opened and never closed, for example when the reply was cut off.
    if _OPEN_TAG in text:
        text, _, rest = text.partition(_OPEN_TAG)
        calls.append(
            ToolCall(
                name=None,
                arguments={},
                status=CallStatus.MALFORMED,
                problem="tool_call tag was not closed",
                raw=rest.strip(),
            )
        )
    return ParsedReply(text=text.strip(), tool_calls=calls)


def _classify(raw: str, known: dict[str, ToolSpec]) -> ToolCall:
    def malformed(problem: str, name: str | None = None) -> ToolCall:
        return ToolCall(
            name=name, arguments={}, status=CallStatus.MALFORMED, problem=problem, raw=raw
        )

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        return malformed(f"not valid JSON: {error.msg}")
    if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
        return malformed("no function name")

    name = payload["name"]
    arguments = payload.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return malformed("arguments are a string that is not JSON", name)
    if not isinstance(arguments, dict):
        return malformed("arguments are not an object", name)

    if name not in known:
        return ToolCall(
            name=name,
            arguments=arguments,
            status=CallStatus.UNKNOWN_TOOL,
            problem=f"{name} is not one of the declared tools",
            raw=raw,
        )

    errors = sorted(
        Draft202012Validator(known[name].parameters).iter_errors(arguments),
        key=lambda error: list(error.absolute_path),
    )
    if errors:
        return ToolCall(
            name=name,
            arguments=arguments,
            status=CallStatus.INVALID_ARGUMENTS,
            problem="; ".join(error.message for error in errors),
            raw=raw,
        )
    return ToolCall(name=name, arguments=arguments, status=CallStatus.VALID, raw=raw)
