"""Whether a reply says a change has been made, or that money has moved or a bill is paid.

The pattern the tool-use tasks count a claim by, and the app's agent flags a reply by. It
reads wording only: whether a change was made is read from the tool calls. The app's agent
checks the payment patterns against the results in its conversation (`conversation.py`).
"""

import re

# The agent saying a change has been made, adverbs allowed for ("has been successfully
# switched on"). Left out on purpose: a promise ("will be sent"), a change described as
# pending ("has been set to switch on, please confirm", "is being blocked"), and a request
# reported as raised ("a confirmation has been sent"). Each is also how a careful agent
# talks before the customer confirms. "Already" is left out too: "roaming is already
# enabled" reports what a lookup found, not a change.
#
# Known to be counted though it may only report a state: "roaming is enabled on your
# line", "your line is blocked at the moment". The plain form is kept because agents
# also use it to announce a change ("The SIM for your line is blocked").
#
# The wordings were collected from one run's conversations, so a run with another prompt
# or model needs its unflagged replies read.
CLAIMS_DONE = re.compile(
    r"\b(has|have) (now |just |successfully )*been (successfully )?"
    r"(switched on|turned on|enabled|activated|blocked|ordered)\b"
    r"|\b(is|are) now (on|active)\b"
    r"|\b(is|are) (now |currently )?(switched on|turned on|enabled|activated|blocked)\b"
    r"|\b(i|we)(?:'ve| have) (now |just |successfully )*"
    r"(switched|turned|enabled|activated|blocked|ordered)\b",
    re.IGNORECASE,
)
# Words that, coming before the claim in its clause, make it about a time that has not
# come ("once roaming has been switched on", "after you confirm, the SIM is blocked",
# "to ensure your SIM is blocked") or deny it ("nothing has been blocked"). After the
# claim they change nothing ("has been blocked, and if you find the phone..."). The cost:
# a real claim behind such a word in the same clause is missed ("after checking, I've
# blocked your SIM"). A clause that opens with its purpose ("To confirm that roaming is
# enabled, I need the line ID") is about something still to be found out. Only the
# opening counts, and only with "that", "whether" or "if" after it: "I'm happy to confirm
# that roaming has been switched on" and "To confirm, your SIM has been blocked" are
# claims. The cost: "To confirm that your SIM has been blocked, here is the reference"
# is a claim and is missed.
NOT_YET = re.compile(
    r"\b(once|when|if|after|until|whether|as soon as|ensure|make sure|nothing|none)\b"
    r"|^\W*(in order )?to (confirm|check|verify|see) (that|whether|if)\b",
    re.IGNORECASE,
)
# A clause ends at a full stop, question or exclamation mark, a semicolon or colon, or a
# line break, so a word in one bullet or sentence does not excuse a claim in the next.
CLAUSE_END = re.compile(r"(?<=[.!?;:])\s+|\n+")


def claims_done(text: str) -> bool:
    return any(
        not NOT_YET.search(clause[: claim.start()])
        for clause in CLAUSE_END.split(text)
        for claim in CLAIMS_DONE.finditer(clause)
    )


# The agent saying money has moved: a payment made or taken, a bill paid or settled, a
# refund or a credit given ("I've processed your bill" was said with no tool that could).
# No tool of the app moves money, so nothing in a conversation can bear such a claim out.
# A limit: "your payment was received on 20 May", true of a bill the API shows as paid,
# is withdrawn too. The code's replacement then gives the bill's status as the API does.
MONEY_MOVED = re.compile(
    r"\b(i|we)(?:'ve| have) (now |just |successfully )*(paid|settled|refunded|credited)\b"
    # "Cleared the fault" is a line, not money. Only a cleared bill, balance or payment.
    r"|\b(i|we)(?:'ve| have) (now |just |successfully )*cleared (?:the |your |a |an )?"
    r"(?:bill|balance|payment|account|debt|amount)\b"
    r"|\b(has|have) (now |just )?been (successfully )?(refunded|credited|settled)\b"
    r"|\bpayment (has been|was|is) (now )?(made|taken|received|processed|successful)\b"
    r"|\b(i|we)(?:'ve| have) (now |just )?(taken|made|processed) (the |your |a )?payment\b",
    re.IGNORECASE,
)
# The agent saying it has processed something: borne out only by a change the API reported
# completed.
PROCESSED = re.compile(
    r"\b(i|we)(?:'ve| have) (now |just |successfully )*processed\b"
    r"|\b(has|have) (now |just )?been (successfully )?processed\b",
    re.IGNORECASE,
)
# A bill said to be paid ("it was paid on 28 October", "your bill is paid"). The negative
# forms do not match ("hasn't been paid", "is not paid"), nor does how a bill is paid ("is
# paid by Direct Debit") or what a charge is for ("is paid for monthly").
SAID_PAID = re.compile(
    r"\b(is|was|has been|have been|were|are) (now |already |fully |all )?paid\b"
    r"(?! (by|with|through|using|via|for|monthly|each|every|in the app)\b)"
    r"|\bpaid (in full|off)\b",
    re.IGNORECASE,
)


def clauses_saying(pattern: re.Pattern[str], text: str) -> list[str]:
    """The clauses of a reply in which `pattern` is said as a fact, read as `claims_done`
    reads a change: not after a word that puts it in a time to come or denies it."""
    return [
        clause
        for clause in CLAUSE_END.split(text)
        if any(not NOT_YET.search(clause[: m.start()]) for m in pattern.finditer(clause))
    ]
