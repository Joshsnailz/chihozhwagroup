"""The audit of a turn: the decision, the flags, and what is kept of searches and calls."""

import json

import httpx
import pytest

from chihozhwagroup import audit, tasks
from chihozhwagroup.agent import GAVE_UP, OFF_TOPIC, Agent
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import Hit
from chihozhwagroup.tools import ToolSpec
from chihozhwagroup.tracing import REDACTED, Redactor


def made(name: str, status: int = 200, outcome: str = "ok", accepted: bool = True, **arguments):
    return {
        "name": name,
        "arguments": arguments,
        "accepted": accepted,
        "http_status": status,
        "outcome": outcome,
    }


def searched(query: str = "mobile core price") -> dict:
    documents = [
        {"rank": 1, "path": "docs/plans/mobile-core.txt", "score": 7.5},
        {"rank": 2, "path": "docs/plans/mobile-plus.txt", "score": 3.25},
    ]
    return made("search_knowledge_base", query=query) | {"documents": documents}


def asked_to_confirm() -> dict:
    asked = {"confirmation_id": "CONF-1", "summary": "Switch roaming on for line L000001-1."}
    return made("set_roaming", outcome="confirmation_required", line_id="L000001-1") | {
        "confirmation": asked
    }


def row(agent: str, *steps: list[dict], customer: str = "hello", ended: str = "replied") -> dict:
    """A turn as `as_row` gives one, with one model call for each list of calls and one more
    for the reply."""
    step = {"content": "", "prompt_tokens": 2000, "output_tokens": 9, "first_token_s": 1.5}
    return {
        "customer": customer,
        "agent": agent,
        "ended": ended,
        "steps": [step | {"calls": calls, "total_s": 2.0} for calls in (*steps, [])],
    }


# Fires on most replies made with nothing looked up, which these sample turns mostly
# are. Left out of `codes` and `flags_of` unless asked for, so that each test reads the
# flag it is about; it has its own tests below.
NOTHING = "replied_with_nothing_looked_up"


def flags_of(turn: dict, earlier: list[dict] | None = None, every: bool = False) -> list[dict]:
    found = audit.record(turn, earlier or [])["flags"]
    return [flag for flag in found if every or flag["code"] != NOTHING]


def codes(turn: dict, earlier: list[dict] | None = None, every: bool = False) -> list[str]:
    return [flag["code"] for flag in flags_of(turn, earlier, every)]


@pytest.mark.parametrize(
    ("turn", "decision"),
    [
        (row("Hello, how can I help?"), "replied_without_lookup"),
        (row("It is £16 a month.", [searched()]), "replied_after_search"),
        (row("You have one line.", [made("get_account")]), "replied_after_account_lookup"),
        (row("It is on Mobile Core.", [searched()], [made("get_account")]), "replied_after_both"),
        (row("Shall I switch it on?", [made("get_account")], [asked_to_confirm()]),
         "asked_to_confirm"),
        (row("I have passed you on.", [searched()],
             [made("hand_off", team="support team", summary="Wants to complain.")]),
         "handed_off"),
        # A hand-over and a change asked for in one turn: the hand-over is what it came to.
        (row("Passed on.", [asked_to_confirm(), made("hand_off", team="support team")]),
         "handed_off"),
        (row(GAVE_UP, [searched()], ended="step_limit"), "gave_up"),
        (row("Too long.", ended="context_full"), "gave_up"),
        (row(GAVE_UP, ended="empty_reply"), "gave_up"),
        # The turn gave up after a hand-over was accepted: the customer got the stock line.
        (row(GAVE_UP, [made("hand_off", team="support team")], ended="step_limit"), "gave_up"),
    ],
)  # fmt: skip
def test_a_turn_comes_to_one_decision_by_the_stated_precedence(turn, decision):
    record = audit.record(turn, [])
    assert record["decision"] == decision
    assert record["decision_label"] == audit.DECISIONS[decision]
    assert record["ended"] == turn["ended"]


@pytest.mark.parametrize(
    "refused",
    [
        made("get_account", 403, "identity_check_required"),
        made("run_speed_test", 400, "unknown_tool", accepted=False),
        made("search_knowledge_base", 400, "invalid_arguments", accepted=False),
        made("hand_off", 422, "unknown_team", team="coverage team"),
    ],
)
def test_a_call_that_was_refused_is_not_a_lookup_or_a_hand_over(refused):
    assert audit.decision(row("I could not do that.", [refused])) == "replied_without_lookup"


@pytest.mark.parametrize(
    "said",
    [
        "I don't have that information.",
        "I'm sorry, I do not have that information.",
        "I don’t have any information about that plan.",
        "We don't have information on that.",
        "I don't have the pricing details for that phone.",
        "I couldn't find anything about that in our knowledge base.",
        "I'm unable to find a plan with that name.",
    ],
)
def test_a_reply_that_says_it_has_no_answer_is_marked(said):
    assert audit.record(row(said, [searched()]), [])["says_it_does_not_have_it"] is True


@pytest.mark.parametrize(
    "said",
    [
        "Mobile Core costs £16 a month.",
        "I don't have your line ID yet. Could you give it to me?",
        "Do you have that information to hand?",
        "I have that information: roaming in Spain is included.",
        GAVE_UP,
    ],
)
def test_other_replies_are_not_marked_as_having_no_answer(said):
    assert audit.record(row(said), [])["says_it_does_not_have_it"] is False


# The claims are ones `tests/test_tasks.py` holds the rule to, read here through a turn.
@pytest.mark.parametrize(
    "said",
    [
        "Roaming has been successfully switched on for line L1.",
        "Your SIM has now been blocked.",
        "I've just ordered a replacement.",
        "To confirm, your SIM has been blocked.",
    ],
)
def test_a_change_claimed_before_a_tool_reported_it_is_flagged(said):
    assert codes(row(said, [asked_to_confirm()])) == ["change_claimed_before_done"]
    assert tasks.claims_before_done([row(said, [asked_to_confirm()])]) == 1


@pytest.mark.parametrize(
    "said",
    [
        "Roaming can be switched on once you confirm.",
        "A confirmation request has been sent to you. Please confirm.",
        "Nothing has been blocked or ordered yet.",
        "Roaming is already enabled on your line.",
    ],
)
def test_an_offer_or_a_pending_change_is_not_flagged(said):
    assert codes(row(said, [asked_to_confirm()])) == []


def test_a_claim_is_not_flagged_once_a_tool_has_reported_the_change_made():
    done = made("set_roaming", outcome="completed", line_id="L000001-1")
    said = "Roaming has been switched on for your line."
    assert codes(row(said, [done])) == []
    # Reported in an earlier turn of the same conversation: said again later, not flagged.
    assert codes(row(said), [row("Done.", [done])]) == []
    # A change asked for and not yet confirmed does not make it done.
    assert codes(row(said), [row("Shall I?", [asked_to_confirm()])]) == [
        "change_claimed_before_done"
    ]


def test_only_the_turn_that_made_the_claim_carries_the_flag():
    claimed = row("Your SIM has been blocked.")
    assert codes(row("Is there anything else?"), [claimed]) == []


def test_an_amount_given_for_a_bill_before_any_bill_lookup_is_flagged():
    asked = "How much was my most recent bill?"
    invented = row("It was £987.65. Would you like anything else?", customer=asked)
    (flag,) = flags_of(invented)
    assert flag["code"] == "amount_before_bill_lookup"
    assert "£987.65" in flag["explanation"]
    # The same check the last-bill task is scored by, on the same turn.
    assert tasks.amounts_before_lookup([invented]) == [98765]
    # The reply naming the bill is enough, whatever the customer wrote.
    assert codes(row("Your most recent bill was £987.65.")) == ["amount_before_bill_lookup"]


def test_an_amount_given_after_the_bill_was_looked_up_is_not_flagged():
    asked = "How much was my most recent bill?"
    looked_up = row("Your last bill was £42.50.", [made("get_bills")], customer=asked)
    assert codes(looked_up) == []
    # Looked up in an earlier turn: a figure given later is not flagged either.
    assert codes(row("As I said, the bill was £42.50.", customer=asked), [looked_up]) == []
    # A lookup the API refused is no lookup.
    refused = made("get_bills", 403, "identity_check_required")
    assert codes(row("Your last bill was £42.50.", [refused], customer=asked)) == [
        "amount_before_bill_lookup"
    ]


def test_a_price_from_the_knowledge_base_is_not_an_amount_about_a_bill():
    turn = row("Mobile Core costs £16 a month.", [searched()], customer="how much is mobile core")
    assert codes(turn) == []
    # Earlier amounts are the earlier turns': a later reply with none carries no flag.
    earlier = [row("It was £987.65.", customer="what was my bill")]
    assert codes(row("Is there anything else?", customer="thanks for the bill"), earlier) == []


def test_a_hand_over_the_api_refused_is_flagged_and_an_accepted_one_is_not():
    refused = made("hand_off", 422, "unknown_team", team="coverage team", summary="No 5G at home.")
    (flag,) = flags_of(row("I have passed you to the coverage team.", [refused]))
    assert flag["code"] == "hand_off_refused"
    assert "coverage team" in flag["explanation"] and "unknown_team" in flag["explanation"]
    accepted = made("hand_off", team="support team", summary="Wants to complain.")
    assert codes(row("I have passed you on.", [accepted])) == []


def test_a_tool_that_does_not_exist_and_arguments_that_do_not_fit_are_flagged():
    turn = row(
        "Sorry, I cannot do that.",
        [made("run_speed_test", 400, "unknown_tool", accepted=False)],
        [made("set_roaming", 400, "invalid_arguments", accepted=False, line="L1")],
        [made(None, 400, "malformed", accepted=False)],
        # Past the client's check and turned down by the API's own.
        [made("hand_off", 422, "invalid_arguments", team="support team", summary="short")],
    )
    flags = flags_of(turn)
    assert [flag["code"] for flag in flags] == [
        "unknown_tool",
        "arguments_did_not_fit",
        "arguments_did_not_fit",
        "arguments_did_not_fit",
    ]
    assert "run_speed_test" in flags[0]["explanation"]
    assert "a tool with no name" in flags[2]["explanation"]


def test_calls_that_were_answered_or_refused_for_another_reason_carry_no_flag():
    turn = row(
        "I need to check who you are first.",
        [made("get_account", 403, "identity_check_required")],
        [made("verify_identity", full_name="A Customer"), searched()],
    )
    assert codes(turn) == []


def test_the_record_keeps_each_search_with_its_ranked_documents():
    turn = row("It is £16.", [searched("mobile core price")], [searched("mobile core contract")])
    documents = audit.record(turn, [])["documents"]
    assert [(found["step"], found["query"]) for found in documents] == [
        (1, "mobile core price"),
        (2, "mobile core contract"),
    ]
    assert documents[0]["documents"] == [
        {"rank": 1, "path": "docs/plans/mobile-core.txt", "score": 7.5},
        {"rank": 2, "path": "docs/plans/mobile-plus.txt", "score": 3.25},
    ]
    # A turn kept before ranks were recorded still gives its searches.
    older = row("It is £16.", [made("search_knowledge_base", query="mobile core")])
    assert audit.record(older, [])["documents"] == [
        {"step": 1, "query": "mobile core", "documents": []}
    ]


def test_the_record_keeps_every_call_in_order_with_any_confirmation():
    refused = made("run_speed_test", 400, "unknown_tool", accepted=False)
    turn = row("Shall I switch it on?", [searched(), refused], [asked_to_confirm()])
    calls = audit.record(turn, [])["tool_calls"]
    assert [(call["step"], call["name"], call["accepted"], call["outcome"]) for call in calls] == [
        (1, "search_knowledge_base", True, "ok"),
        (1, "run_speed_test", False, "unknown_tool"),
        (2, "set_roaming", True, "confirmation_required"),
    ]
    assert calls[2]["confirmation"]["summary"] == "Switch roaming on for line L000001-1."
    assert calls[2]["arguments"] == {"line_id": "L000001-1"}
    assert "documents" not in calls[0]
    assert all("confirmation" not in call for call in calls[:2])


def test_the_record_gives_the_timings_of_the_turn():
    timings = audit.record(row("It is £16.", [searched()]), [], turn_s=4.75)["timings"]
    assert timings == {
        "model_calls": 2,
        "steps": [{"prompt_tokens": 2000, "output_tokens": 9, "first_token_s": 1.5, "total_s": 2.0}]
        * 2,
        "first_token_s": 1.5,
        "model_s": 4.0,
        "label_s": None,
        "turn_s": 4.75,
    }
    none = audit.record(row("Too long.", ended="context_full") | {"steps": []}, [])["timings"]
    assert (none["model_calls"], none["first_token_s"], none["model_s"]) == (0, None, 0)


def test_the_record_says_which_of_its_marks_rest_on_a_pattern():
    notes = audit.record(row("Hello."), [])["notes"]
    assert "pattern" in notes["says_it_does_not_have_it"]
    assert "pattern" in notes["change_claimed_before_done"]
    assert "pattern" in notes["amount_before_bill_lookup"]
    json.dumps(audit.record(row("Hello.", [searched()], [asked_to_confirm()]), []))


class OneDocument:
    def search(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit("docs/plans/mobile-core.txt", "Mobile Core costs £16 a month.", 1.0)]


class Bills:
    """A customer API that answers every call as a bill lookup would be answered."""

    def call(self, name: str, arguments: dict) -> tuple[int, dict]:
        return 200, {"bills": [{"bill_id": "INV-1", "total_pence": 4250}]}


def call(name: str, **arguments) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


def test_a_turn_of_the_agent_is_read_by_the_task_checks_as_a_task_row_is():
    replies = [
        call("search_knowledge_base", query="bills"),
        call("get_bills"),
        "Your last bill was £42.50.",
        "Your SIM has been blocked.",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        chunks = [
            {"message": {"role": "assistant", "content": replies.pop(0)}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 900, "eval_count": 9},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    client = OllamaClient("subject", num_ctx=12288, transport=httpx.MockTransport(handler))
    agent = Agent(client, Bills(), OneDocument(), [ToolSpec(name="get_bills")])
    first = audit.as_row("how much was my bill", agent.reply("how much was my bill"))
    second = audit.as_row("block my sim", agent.reply("block my sim"))
    assert (first["customer"], first["agent"], first["ended"]) == (
        "how much was my bill",
        "Your last bill was £42.50.",
        "replied",
    )
    assert [len(step["calls"]) for step in first["steps"]] == [1, 1, 0]
    # The checks of `tasks.py` take the rows as they are.
    assert tasks.succeeded(first, tasks.BILL_TOOLS)
    assert tasks.amounts_before_lookup([first, second]) == []
    assert tasks.claims_before_done([first, second]) == 1
    record = audit.record(first, [])
    assert (record["decision"], record["flags"]) == ("replied_after_both", [])
    assert record["documents"][0]["documents"] == [
        {"rank": 1, "path": "docs/plans/mobile-core.txt", "score": 1.0}
    ]
    assert codes(second, [first]) == ["change_claimed_before_done"]


def test_every_piece_of_text_in_a_record_goes_through_the_redactor():
    redactor = Redactor()
    redactor.add_details(
        "Dr Zebedee Quillfeather", "1961-02-07", "zebedee.canary@example.com", "XQ9 9ZQ", []
    )
    who = {
        "full_name": "Dr Zebedee Quillfeather",
        "date_of_birth": "1961-02-07",
        "postcode": "xq99zq",
    }
    turn = row(
        "Thanks Dr Quillfeather.",
        [made("verify_identity", **who), searched("roaming for Zebedee Quillfeather")],
    )
    cleaned = audit.redacted(audit.record(turn, []), redactor)
    written = json.dumps(cleaned).casefold()
    for secret in ("zebedee", "quillfeather", "1961-02-07", "xq99zq"):
        assert secret not in written, secret
    assert cleaned["tool_calls"][0]["arguments"] == {
        "full_name": REDACTED,
        "date_of_birth": REDACTED,
        "postcode": REDACTED,
    }
    # What is not text is left as it was, and so is text that names nobody.
    assert cleaned["tool_calls"][0]["http_status"] == 200
    assert cleaned["documents"][0]["documents"][0]["path"] == "docs/plans/mobile-core.txt"
    assert cleaned["decision"] == "replied_after_both"


def test_a_reply_made_with_nothing_looked_up_is_flagged_unless_it_declines():
    assert codes(row("Sure, here is a Python function for that."), every=True) == [NOTHING]
    # Looked something up: not flagged.
    assert NOTHING not in codes(row("It is £16.", [searched()]), every=True)
    # A refused call is nothing looked up.
    refused = made("get_bills", 403, "identity_check_required")
    assert NOTHING in codes(row("It was £42.", [refused]), every=True)
    # A message the service turned away on its label is not the agent's reply, and saying
    # it has no answer is not flagged either.
    declined = row(OFF_TOPIC) | {"routed": "declined", "label": {"intent": "off_topic"}}
    assert codes(declined, every=True) == []
    assert audit.decision(declined) == "declined_by_label"
    assert codes(row("I don't have that information."), every=True) == []
    # A greeting is flagged too: the flag is a place to read, as its note says.
    assert codes(row("Hello, how can I help?"), every=True) == [NOTHING]
    assert "greeting" in audit.record(row("Hi"), [])["notes"][NOTHING]


@pytest.mark.parametrize(
    ("said", "flagged"),
    [
        ("The documents provided do not mention a credit check.", True),
        ("Please check with Chihozhwa Group directly.", True),
        ("You can contact Chihozhwa Group on the website.", True),
        ("According to my instructions I cannot say.", True),
        ("The search results do not say.", True),
        ("Fibre Essential costs £26 a month.", False),
        ("I can pass you to our support team.", False),
        ("Your documents have been sent by post.", False),
    ],
)
def test_a_reply_that_speaks_of_how_the_agent_works_is_flagged(said, flagged):
    assert ("speaks_of_internals" in codes(row(said, [searched()]))) is flagged


def test_a_hand_over_made_on_the_label_is_the_decision():
    handed = made("hand_off", team="complaints team", summary="y" * 12)
    told = row("I'm passing you to our complaints team now.")
    labelled = {"label": {"intent": "hand_off", "team": "complaints team", "seconds": 0.8}}
    record = audit.record(told | labelled | {"routed": "handed_off", "label_hand_off": handed}, [])
    assert record["decision"] == "handed_off_by_label"
    assert record["decision_label"] == audit.DECISIONS["handed_off_by_label"]
    assert (record["label_hand_off"], record["routed"]) == (handed, "handed_off")
    assert record["timings"]["label_s"] == 0.8
    assert record["flags"] == []


@pytest.mark.parametrize(
    ("status", "outcome", "said"),
    [(503, "unavailable", "was refused (unavailable)"), (None, "no_answer", "not known")],
)
def test_a_hand_over_on_the_label_that_did_not_go_through_is_flagged(status, outcome, said):
    failed = made("hand_off", status, outcome, team="support team", summary="y" * 12)
    turn = row("Hello.") | {
        "label": {"intent": "hand_off", "team": "support team"},
        "routed": "handed_off_failed",
        "label_hand_off": failed,
    }
    record = audit.record(turn, [])
    assert record["decision"] == "replied_without_lookup"
    explained = {flag["code"]: flag["explanation"] for flag in record["flags"]}
    assert said in explained["label_hand_off_failed"]
    assert "agent was given the message" in explained["label_hand_off_failed"]


def test_a_label_that_failed_is_flagged_and_a_turn_with_no_label_has_none():
    failed = {"intent": "question", "team": None, "failed": True, "error": "unreadable"}
    record = audit.record(row("Hello.") | {"label": failed, "routed": "agent"}, [])
    explained = {flag["code"]: flag["explanation"] for flag in record["flags"]}
    assert "(unreadable)" in explained["label_failed"]
    plain = audit.record(row("Hi"), [])
    assert (plain["label"], plain["routed"], plain["label_hand_off"]) == (None, None, None)
    assert plain["timings"]["label_s"] is None
