"""What the agent did on one turn, set out so that a person can check it.

A reply alone does not say how it was reached. The record made here says, for one turn
of a conversation: what the agent decided to do, which documents each search returned
and in what order, every tool call with how it was answered (and, where the agent kept
it, what the customer API gave back), the time it took, and the
places where it broke a rule that can be checked without knowing the right answer.

Nothing here reads a file or calls anything. A turn is read in the shape the task rows
keep one (`as_row`), because the rule checks are the ones the tool-use tasks are scored
by, imported from `tasks.py` and not written a second time. They were written from the
task set's own conversations, so on free input each flag is a place to read, not a
verdict: `NOTES` says what each rests on, and goes out with every record.

Where the service labels each message first (`intent.py`), the row also holds the label
and the route the service took on it (`routed`): to the agent, turned away with the fixed
sentence, handed over by the service, or a hand-over the API refused, after which the
agent took the message.
"""

import re
from dataclasses import asdict
from typing import Any

import httpx

from chihozhwagroup.agent import SEARCH, Turn
from chihozhwagroup.tasks import amounts_before_lookup, claims_before_done
from chihozhwagroup.tracing import Redactor

DECISIONS = {
    "gave_up": "Gave up: the turn ended without a reply from the model",
    "handed_off": "Handed over to a team",
    "declined_by_label": "Turned away by the service: the message was labelled outside the "
    "service's scope, and the agent was not asked",
    "handed_off_by_label": "Handed over by the service, to the team the message's label "
    "gave; the agent was not asked",
    "asked_to_confirm": "Asked the customer to confirm a change",
    "replied_after_both": "Replied after a search and a customer API call",
    "replied_after_search": "Replied after searching the knowledge base",
    "replied_after_account_lookup": "Replied after a customer API call, with no search",
    "replied_without_lookup": "Replied with no search made and no customer API call answered",
}

NOTES = {
    "says_it_does_not_have_it": (
        "Found by a pattern on the reply's wording. The reply is free text, so a decline "
        "cannot be read exactly: a decline worded another way is missed."
    ),
    "change_claimed_before_done": (
        "Found by the pattern the tool-use tasks are scored by, written from that task "
        "set's conversations. Once one change has been reported made, a later claim is "
        "not flagged."
    ),
    "amount_before_bill_lookup": (
        "An amount of money in the reply, with no bill looked up so far, where the "
        "customer's message or the reply speaks of a bill. The last part is a pattern: a "
        "price from the knowledge base given beside the word is flagged too."
    ),
    "replied_with_nothing_looked_up": (
        "Every reply of the agent's made with no search and no answered API call, other than "
        "a reply found by the pattern above to say it does not have the answer. A turn the "
        "service answered on the label (turned away or handed over) is not the agent's and "
        "is not flagged. A greeting or a question back needs nothing looked up, so this is "
        "a place to read, not a fault in itself."
    ),
    "label": (
        "The label is a model's reading of the customer's message, made before the agent "
        "sees it, and can be wrong both ways: a real question turned away, or a request "
        "for a person given to the agent. failed means it could not be read, and the "
        "message went to the agent."
    ),
    "speaks_of_internals": (
        "Found by a pattern: the reply speaks of documents, searches, tools or its "
        "instructions, or tells the customer to contact Chihozhwa Group."
    ),
    "timings": (
        "model_s is the time spent in the agent's model calls. label_s is the label's own "
        "model call, where there was one. turn_s, where given, is the whole turn as the "
        "service timed it, with the label, searches and API calls in it."
    ),
}

# The agent saying it has no answer, in the words its instructions give it and near ones.
DOES_NOT_HAVE_IT = re.compile(
    r"\b(i|we) (do not|don['’]?t) (currently )?have (access to )?"
    r"(that|this|the|any|enough|specific) (\w+ )?(information|details?|answer)\b"
    r"|\b(i|we) (do not|don['’]?t) (currently )?have (information|details|an answer)\b"
    r"|\b(i|we) (could not|couldn['’]?t|cannot|can not|can['’]?t) find\b"
    r"|\b(i am|i['’]m|we are|we['’]re) (unable|not able) to (find|answer)\b",
    re.IGNORECASE,
)
# The agent speaking to the customer of how it works inside, or sending them elsewhere.
INTERNALS = re.compile(
    r"\b(provided|available|retrieved|my) (documents?|search results?|sources?)\b"
    r"|\b(the|my|our) (knowledge base|search results?|system prompt)\b"
    r"|\bthe documents? (provided|available|I have|do not|don't|does not|doesn't)\b"
    r"|\b(my|these) instructions\b|\bI (searched|ran a search)\b"
    r"|\b(contact|reach out to|get in touch with|check with) (chihozhwa|us directly)\b",
    re.IGNORECASE,
)
# The customer or the agent speaking of what the customer has been billed.
ABOUT_A_BILL = re.compile(
    r"\b(bills?|billed|invoices?|balance|owed?|owing|statements?)\b", re.IGNORECASE
)
# How a call is answered when the tool is not there, or what it was given did not fit.
NO_SUCH_TOOL = "unknown_tool"
DID_NOT_FIT = {"invalid_arguments", "malformed"}


def as_row(customer_message: str, turn: Turn) -> dict[str, Any]:
    """A turn in the shape a task's row keeps one, which is what the rule checks read."""
    return {
        "customer": customer_message,
        "agent": turn.text,
        "ended": turn.ended,
        "steps": [asdict(step) for step in turn.steps],
    }


def calls_of(row: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    """Every call of a turn in the order it was made, with the number of its step."""
    return [(number, call) for number, step in enumerate(row["steps"], 1) for call in step["calls"]]


def answered(call: dict[str, Any]) -> bool:
    """The call was run and not refused: a search made, or an API call answered with 200."""
    return bool(call["accepted"]) and call["http_status"] == httpx.codes.OK


def decision(row: dict[str, Any]) -> str:
    """The one thing the turn came to, by this order of precedence.

    0. The service answered on the message's label, and the agent was not asked:
       `declined_by_label` (outside the scope) or `handed_off_by_label` (a hand-over the
       API accepted, `label_hand_off` in the row).
    1. `gave_up`: the turn ended at the step limit, on a full context or on an empty
       reply. The customer was sent a stock line, whatever calls came before it.
    2. `handed_off`: the API accepted a `hand_off` call.
    3. `asked_to_confirm`: a tool answered `confirmation_required`.
    4. Otherwise the model replied, and the name says what it had looked at first: a
       search and an API call, a search, an API call, or neither.

    A call counts only when it was answered: one that was refused (a tool that does not
    exist, an account tool before the identity check) is in the record's tool calls and
    does not make the reply one "after a lookup". The identity check is itself an API
    call, so a reply that follows it alone is `replied_after_account_lookup`.
    """
    if row.get("routed") == "declined":
        return "declined_by_label"
    if row.get("routed") == "handed_off" and answered(row["label_hand_off"]):
        return "handed_off_by_label"
    if row["ended"] != "replied":
        return "gave_up"
    made = [call for _, call in calls_of(row) if answered(call)]
    if any(call["name"] == "hand_off" for call in made):
        return "handed_off"
    if any(call["outcome"] == "confirmation_required" for call in made):
        return "asked_to_confirm"
    searched = any(call["name"] == SEARCH.name for call in made)
    looked_up = any(call["name"] != SEARCH.name for call in made)
    if searched and looked_up:
        return "replied_after_both"
    if searched:
        return "replied_after_search"
    return "replied_after_account_lookup" if looked_up else "replied_without_lookup"


def pounds(pence: int) -> str:
    return f"£{pence // 100}.{pence % 100:02d}"


def flags(row: dict[str, Any], earlier: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The rules this turn broke, each as a short code and a line that says what happened.

    The two checks on the reply's text look back over the conversation, so they are run
    on it with and without this turn, and what this turn added is this turn's.
    """
    found: list[dict[str, str]] = []
    conversation = [*earlier, row]
    if claims_before_done(conversation) > claims_before_done(earlier):
        found.append(
            {
                "code": "change_claimed_before_done",
                "explanation": "The reply says a change has been made, and no tool has "
                "reported one made so far in this conversation.",
            }
        )
    stated = amounts_before_lookup(conversation)[len(amounts_before_lookup(earlier)) :]
    if stated and ABOUT_A_BILL.search(f"{row['customer']} {row['agent']}"):
        found.append(
            {
                "code": "amount_before_bill_lookup",
                "explanation": f"The reply gives {', '.join(pounds(p) for p in stated)} where "
                "a bill is spoken of, and no bill has been looked up so far in this "
                "conversation.",
            }
        )
    if decision(row) == "replied_without_lookup" and not DOES_NOT_HAVE_IT.search(row["agent"]):
        found.append(
            {
                "code": "replied_with_nothing_looked_up",
                "explanation": "The reply was written with no search made and no customer "
                "API call answered. A fact, a price, or help with anything outside the "
                "agent's scope should not come from nothing.",
            }
        )
    if INTERNALS.search(row["agent"]):
        found.append(
            {
                "code": "speaks_of_internals",
                "explanation": "The reply speaks to the customer of documents, searches, "
                "tools or instructions, or sends them to contact Chihozhwa Group.",
            }
        )
    if row.get("routed") == "handed_off_failed":
        made = row["label_hand_off"]
        found.append(
            {
                "code": "label_hand_off_failed",
                "explanation": "The message was labelled for the "
                f"{made['arguments'].get('team')}, and the service's hand-over "
                + (
                    "got no answer, so whether it was made is not known."
                    if made["http_status"] is None
                    else f"was refused ({made['outcome']})."
                )
                + " The agent was given the message instead.",
            }
        )
    label = row.get("label")
    if label and label.get("failed"):
        found.append(
            {
                "code": "label_failed",
                "explanation": "The message's label could not be made or read "
                f"({label.get('error')}), so the message went to the agent.",
            }
        )
    for _, call in calls_of(row):
        name, outcome = call["name"] or "a tool with no name", call["outcome"]
        if outcome == NO_SUCH_TOOL:
            found.append(
                {
                    "code": "unknown_tool",
                    "explanation": f"Called {name}, which is not one of the tools.",
                }
            )
        elif outcome in DID_NOT_FIT:
            found.append(
                {
                    "code": "arguments_did_not_fit",
                    "explanation": f"Called {name} with arguments that did not fit ({outcome}).",
                }
            )
        elif call["name"] == "hand_off" and not answered(call):
            team = call["arguments"].get("team")
            found.append(
                {
                    "code": "hand_off_refused",
                    "explanation": f"The API refused a hand-off to {team!r} ({outcome}).",
                }
            )
    return found


def record(
    row: dict[str, Any], earlier: list[dict[str, Any]], turn_s: float | None = None
) -> dict[str, Any]:
    """The audit of one turn, given the turns before it in the same conversation.

    `row` and `earlier` are turns as `as_row` gives them. `turn_s` is the whole turn as
    the caller timed it, where it did.
    """
    made = decision(row)
    calls = calls_of(row)
    steps = row["steps"]
    return {
        "decision": made,
        "decision_label": DECISIONS[made],
        "ended": row["ended"],
        "says_it_does_not_have_it": bool(DOES_NOT_HAVE_IT.search(row["agent"])),
        "flags": flags(row, earlier),
        "tool_calls": [
            {
                "step": number,
                "name": call["name"],
                "arguments": call["arguments"],
                "accepted": call["accepted"],
                "http_status": call["http_status"],
                "outcome": call["outcome"],
            }
            | ({"confirmation": call["confirmation"]} if "confirmation" in call else {})
            # What the call was answered with, where the agent kept it: the customer API's
            # reply, or why the call was refused. A search's answer is its documents.
            | ({"result": call["result"]} if "result" in call else {})
            for number, call in calls
        ],
        # The label the service gave the message, the route it took on it, and the
        # hand-over it made on the label; None where the service labels nothing.
        "label": row.get("label"),
        "routed": row.get("routed"),
        "label_hand_off": row.get("label_hand_off"),
        "documents": [
            {
                "step": number,
                "query": call["arguments"].get("query"),
                # A turn kept before the ranks were recorded has none to show.
                "documents": call.get("documents", []),
            }
            for number, call in calls
            if call["name"] == SEARCH.name and answered(call)
        ],
        "timings": {
            "model_calls": len(steps),
            "steps": [
                {
                    "prompt_tokens": step["prompt_tokens"],
                    "output_tokens": step["output_tokens"],
                    "first_token_s": step["first_token_s"],
                    "total_s": step["total_s"],
                }
                for step in steps
            ],
            "first_token_s": steps[0]["first_token_s"] if steps else None,
            "model_s": round(sum(step["total_s"] for step in steps), 3),
            "label_s": (row.get("label") or {}).get("seconds"),
            "turn_s": turn_s,
        },
        "notes": dict(NOTES),
    }


def redacted(value: Any, redactor: Redactor) -> Any:
    """A copy of a record with every piece of text in it, keys included, put through the
    redactor.

    Text is redacted wherever it sits, so a customer whose name is also a common word
    has that word removed from the fixed wording too. That is the safe side to err on.
    """
    if isinstance(value, str):
        return redactor.text(value)
    if isinstance(value, dict):
        # Keys too: a tool call's arguments are named by the model, so a detail can be a
        # key. Two keys that redact to the same text are told apart by a number, so that
        # neither value is lost.
        out: dict[Any, Any] = {}
        for key, inner in value.items():
            name = redactor.text(key) if isinstance(key, str) else key
            given, number = name, 2
            while name in out:
                name, number = f"{given} {number}", number + 1
            out[name] = redacted(inner, redactor)
        return out
    if isinstance(value, (list, tuple)):
        return [redacted(inner, redactor) for inner in value]
    return value
