"""Score a reply against a question's answer key, by rule and with no model.

This is the first, cheap measure. It checks what was done (answered, handed off, or
declined) and, for an answer, whether the reply holds the value in the key. It is strict
about the value and blind to everything else: a reply that gives the right price and
then adds something false still matches. A judged measure of groundedness comes later
and does not replace this one.

Answers that are lists (the steps of a procedure, the plans an offer covers) are not
scored here, and are reported as such.
"""

import re
from typing import Any

ACTIONS = ("answer", "hand_off", "decline")
NUMBER_WORDS = {
    word: str(number)
    for number, word in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
        ]
    )
}


def amounts_in_pence(text: str) -> set[int]:
    """Every sum of money in the text, in pence: `£16`, `£16.00`, `16 pounds`, `40p`."""
    found: set[int] = set()
    lowered = text.lower().replace(",", "")
    for pounds, pence in re.findall(r"£\s*(\d+)(?:\.(\d{1,2}))?", lowered):
        found.add(int(pounds) * 100 + int(pence.ljust(2, "0") if pence else 0))
    for pounds, pence in re.findall(r"\b(\d+)(?:\.(\d{1,2}))?\s*(?:pounds?|gbp|quid)\b", lowered):
        found.add(int(pounds) * 100 + int(pence.ljust(2, "0") if pence else 0))
    for pounds, pence in re.findall(r"\b(\d+) pounds? (?:and )?(\d+) pence\b", lowered):
        found.add(int(pounds) * 100 + int(pence))
    for pence in re.findall(r"\b(\d+)\s*(?:p|pence)\b", lowered):
        found.add(int(pence))
    if re.search(r"\b(free|no charge|nothing|at no (?:extra )?(?:cost|charge))\b", lowered):
        found.add(0)
    return found


def words(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.\d+)?", text.lower().replace(",", ""))
    return [NUMBER_WORDS.get(token, token) for token in tokens]


def yes_or_no(reply: str) -> bool | None:
    first = re.findall(r"[a-z']+", reply.lower())[:6]
    for word in first:
        if word in ("yes", "yep", "yeah"):
            return True
        if word in ("no", "nope", "not", "cannot", "can't", "isn't", "doesn't", "won't"):
            return False
    return None


def matches(question: dict, reply: str) -> bool | None:
    """Whether the reply holds the answer. None when this answer cannot be scored by rule."""
    answer: Any = question["answer"]
    text: str = question["answer_text"]
    if isinstance(answer, list):
        return None
    if isinstance(answer, bool):
        return yes_or_no(reply) is answer
    lowered = reply.lower()
    if question["type"] == "compare":
        if answer == "same":
            return bool(re.search(r"\b(same|equal|identical|no difference|neither)\b", lowered))
        return text.lower() in lowered and not re.search(r"\b(same|equal)\b", lowered)
    if "£" in text or re.fullmatch(r"\d+p", text) or text == "free":
        wanted = amounts_in_pence(text)
        return bool(wanted) and wanted <= amounts_in_pence(reply)
    said = words(reply)
    return all(token in said for token in words(text) if token not in ("the", "a", "an"))


def score(question: dict, action: str, reply: str) -> dict:
    """What was expected, what was done, and whether an answer held the key's value."""
    expected = question["expected"]
    result: dict[str, Any] = {
        "expected": expected,
        "action": action,
        "right_action": action == expected,
        "answer_matches": None,
        "correct": None,
    }
    if expected == "answer":
        held = matches(question, reply) if action == "answer" else False
        result["answer_matches"] = held
        result["correct"] = held
    elif expected == "hand_off":
        team = str(question["answer"]).lower().removesuffix(" team")
        result["names_the_team"] = team in reply.lower()
        result["correct"] = action == "hand_off"
    else:
        result["correct"] = action == "decline"
    return result
