"""The tools block and the tool-call parser, without a model."""

import pytest

from chihozhwagroup.tools import (
    CallStatus,
    ToolSpec,
    add_tools_to_messages,
    parse_reply,
    render_tools_block,
)

CHECK_OUTAGE = ToolSpec(
    name="check_outage",
    description="Check for a network outage at a postcode.",
    parameters={
        "type": "object",
        "properties": {"postcode": {"type": "string"}},
        "required": ["postcode"],
    },
)
RAISE_TICKET = ToolSpec(
    name="raise_ticket",
    description="Raise a support ticket.",
    parameters={
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "priority": {"type": "string", "enum": ["low", "high"]},
        },
        "required": ["summary"],
    },
)
TOOLS = [CHECK_OUTAGE, RAISE_TICKET]


def call(name: str, arguments: str) -> str:
    return f'<tool_call>\n{{"name": "{name}", "arguments": {arguments}}}\n</tool_call>'


def test_tools_block_matches_the_published_qwen3_format():
    block = render_tools_block([CHECK_OUTAGE])
    assert block == (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        '{"type": "function", "function": {"name": "check_outage", "description": '
        '"Check for a network outage at a postcode.", "parameters": {"type": "object", '
        '"properties": {"postcode": {"type": "string"}}, "required": ["postcode"]}}}\n'
        "</tools>\n\n"
        "For each function call, return a json object with function name and arguments "
        "within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>"
    )


def test_tools_go_at_the_end_of_the_system_prompt():
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    result = add_tools_to_messages(messages, TOOLS)
    assert result[0]["content"].startswith("Be brief.\n\n# Tools\n\n")
    assert result[1:] == messages[1:]
    assert messages[0]["content"] == "Be brief."


def test_a_system_message_is_created_when_there_is_none():
    result = add_tools_to_messages([{"role": "user", "content": "Hi"}], TOOLS)
    assert result[0]["role"] == "system"
    assert result[0]["content"].startswith("# Tools")


def test_no_tools_leaves_messages_unchanged():
    messages = [{"role": "user", "content": "Hi"}]
    assert add_tools_to_messages(messages, []) == messages


def test_openai_shape_round_trip():
    assert ToolSpec.from_openai(CHECK_OUTAGE.to_openai()) == CHECK_OUTAGE


def test_plain_text_reply():
    reply = parse_reply("Your bill is due on the 3rd.", TOOLS)
    assert reply.text == "Your bill is due on the 3rd."
    assert reply.tool_calls == []


def test_valid_call():
    reply = parse_reply(call("check_outage", '{"postcode": "SW1A 1AA"}'), TOOLS)
    assert reply.text == ""
    (only,) = reply.tool_calls
    assert only.status is CallStatus.VALID
    assert only.name == "check_outage"
    assert only.arguments == {"postcode": "SW1A 1AA"}


def test_call_to_an_undeclared_tool_is_kept_and_labelled():
    reply = parse_reply(call("run_speed_test", "{}"), TOOLS)
    (only,) = reply.tool_calls
    assert only.status is CallStatus.UNKNOWN_TOOL
    assert only.name == "run_speed_test"
    assert reply.valid_calls == []
    assert reply.rejected_calls == [only]


@pytest.mark.parametrize(
    ("arguments", "expected_problem"),
    [
        ("{}", "'postcode' is a required property"),
        ('{"postcode": 12345}', "12345 is not of type 'string'"),
    ],
)
def test_arguments_are_checked_against_the_schema(arguments, expected_problem):
    (only,) = parse_reply(call("check_outage", arguments), TOOLS).tool_calls
    assert only.status is CallStatus.INVALID_ARGUMENTS
    assert expected_problem in only.problem


def test_enum_is_enforced():
    arguments = '{"summary": "No signal", "priority": "urgent"}'
    (only,) = parse_reply(call("raise_ticket", arguments), TOOLS).tool_calls
    assert only.status is CallStatus.INVALID_ARGUMENTS


def test_broken_json_is_malformed_and_the_raw_text_is_kept():
    raw = '{"name": "check_outage", "arguments": {"postcode": "SW1A'
    (only,) = parse_reply(f"<tool_call>\n{raw}\n</tool_call>", TOOLS).tool_calls
    assert only.status is CallStatus.MALFORMED
    assert only.raw == raw


def test_unclosed_tag_is_malformed():
    reply = parse_reply('One moment.\n<tool_call>\n{"name": "check_outage", "argu', TOOLS)
    assert reply.text == "One moment."
    (only,) = reply.tool_calls
    assert only.status is CallStatus.MALFORMED
    assert "not closed" in only.problem


def test_arguments_given_as_a_json_string_are_accepted():
    payload = (
        '<tool_call>{"name": "check_outage", "arguments": "{\\"postcode\\": \\"M1\\"}"}</tool_call>'
    )
    (only,) = parse_reply(payload, TOOLS).tool_calls
    assert only.status is CallStatus.VALID
    assert only.arguments == {"postcode": "M1"}


def test_missing_arguments_default_to_empty():
    no_arguments = ToolSpec(name="list_plans")
    (only,) = parse_reply(
        '<tool_call>{"name": "list_plans"}</tool_call>', [no_arguments]
    ).tool_calls
    assert only.status is CallStatus.VALID
    assert only.arguments == {}


def test_text_and_two_calls_in_one_reply():
    content = (
        "Let me check.\n"
        + call("check_outage", '{"postcode": "M1 1AE"}')
        + "\n"
        + call("raise_ticket", '{"summary": "Slow broadband"}')
    )
    reply = parse_reply(content, TOOLS)
    assert reply.text == "Let me check."
    assert [c.name for c in reply.valid_calls] == ["check_outage", "raise_ticket"]
