"""Score a reply against a question's answer key, by rule and with no model.

This is the first, cheap measure. It checks what was done (answered, handed off, or
declined) and, for an answer, whether the reply holds the value in the key. It is strict
about the value and blind to everything else: a reply that gives the right price and
then adds something false still matches. A judged measure of groundedness comes later
and does not replace this one.

Answers that are lists (the steps of a procedure, the plans an offer covers) are not
scored here, and are reported as such.

How each kind of key is read, and where the reading is known to err:

- Which of two (compare): the question names both options, so finding the key's name in
  the reply shows nothing. The reply is read for the option it puts ahead: the first
  sentence that names an option beside a comparative word decides ("not better than"
  is read the other way round). A sentence that says it cannot tell, or that offers
  both ("better in A or B"), puts neither ahead. A reply that names one option only is
  read as choosing it, unless a sentence of it says something cannot be told: "A has
  71%. B's figure is not mentioned." chooses neither. What cannot be told is known by
  a fixed list of phrases (`CANNOT_TELL`), so a missing figure put another way still
  reads as the one option chosen ("A has 71%. The other town is not covered in what I
  have.", "I only have 71% for A."). A reply that gives both figures and puts neither ahead is counted right when
  both figures are the key's; the figures are looked for anywhere in the reply, so one
  that gives them the wrong way round passes. Misread: a comparative about something
  else ("keeps more money in your pocket" on a question of the lower payment), a winner
  named in a sentence that lists the other option first ("Between A and B, the better
  one is A"), a winner put as "ahead of" the other, and a sentence that speaks of both
  networks at once. A winner named in a sentence that also says something cannot be
  told is not seen ("A is better than B, though I cannot say anything about indoor
  signal"), and nor is one named alone beside such a sentence ("A. I cannot say
  anything about indoor signal."), nor one named after the question is said back with
  "whether" ("You asked whether A or B is better. A."). "Not available" alone is taken
  as an answer and not as a missing figure, since a town may have no 5G; but it is not
  read as a figure of nothing, so "A. 5G is not available in B." names both, puts
  neither ahead and fails.
- Level (compare, "they are the same"): no option put ahead, no figure of the kind
  compared other than the one they share, and one sentence that speaks of the two
  (both named, or "both", "each", "neither", or "they" or "the two" within three words
  before) with a word for sameness that is not denied; or the two spoken of with the
  figure they share and nothing said to be not available. A word for sameness in a
  sentence with the shared figure also counts. A plain "the coverage is the same",
  "there is no difference" or "they are pretty much the same" fails: nothing in the
  sentence speaks of the two within reach. "The same" said of something else passes
  when the two are its subject ("they asked the same question yesterday"), when the
  sentence has "both", "each" or "neither" ("each customer gets the same message"),
  and when it holds the shared figure as a bare number ("call the same tool again
  within 24 months" on a key of 24).
  Sentences that cannot tell are left out of all of these. A figure is seen only with
  the unit the key is in, so a second figure written bare or in another unit passes
  ("one has 128 GB and the other 1 TB"). A second figure of the same kind about
  something else fails the reply ("both have 256 GB; the dearer one has 8 GB of
  memory"), and so does a figure for the other network in the same sentence ("both
  have 99% 4G coverage and 60% 5G coverage"). On a price, one option called free is
  not seen as a second figure ("A is £18 a month and B is free" passes), and a denial
  is seen only in the two words before the word for sameness ("both are not exactly at the
  same level" passes).
- Who does it: the first actor the reply names as doing it, leaving out one it says
  does not or cannot. "You need to ask an agent, who makes the change" and "You will
  need to contact us, and we will make the change" read as the customer. "This is not
  your responsibility: an agent does it" reads as nobody, since a colon does not end
  the reach of "not".
- Yes or no: the first yes or no word in the opening six. An answer that opens with
  neither ("Full fibre is available in Canterbury.") is marked wrong. A question the
  rewording turned round is scored against the key of the question as it was written.
- Nothing to pay ("free", and a key of £0.00): `NO_CHARGE`. A remark that something
  else is free passes ("the setup fee is £10 and there is no delivery charge"), and so
  does a charge with a limit ("you will not be charged more than £10"). "There isn't a
  setup fee" is not read as free.
- A sentence (a step of a procedure): one word in eight of the key may be missing, but
  not a number or a word that turns the meaning round ("not", "off").
- A bare number in the key matches any reply that holds that number.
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


# Ways of saying there is nothing to pay: "free", "no setup fee", "you do not pay anything".
NO_CHARGE = (
    r"\b(?:free|no charge|nothing|at no (?:extra |additional )?(?:cost|charge)"
    r"|no (?:\w+ )?(?:fee|charge|cost)s?)\b"
    r"|(?:\bnot|n't) (?:pay|cost|charge|be charged)(?: you)? (?:anything|a penny)\b"
    r"|(?:\bnot|n't) be charged\b"
)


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
    if re.search(NO_CHARGE, lowered):
        found.add(0)
    return found


def words(text: str) -> list[str]:
    """Lower-case words, numbers as digits, plurals as singulars: `24-month` is `24 months`."""
    tokens = re.findall(r"[a-z0-9]+(?:\.\d+)?", text.lower().replace(",", ""))
    tokens = [NUMBER_WORDS.get(token, token) for token in tokens]
    return [
        t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in tokens
    ]


# Who carries something out, as the key puts it and as a reply to a customer puts it.
ACTORS = {
    "the customer": r"\byou(rself)? (need|have|do|can|are|must|should|pay|set|switch|send|make|"
    r"change|enter|scan|call|download|request|get|turn|will need|will have)\b|\byourself\b"
    r"|\bthe customer\b|\byour (own )?responsibility\b",
    "a support agent": r"\b(an?|the|our|support) agents?\b|\bwe (can|will|do|need)\b|\bour team\b",
    "the system, automatically": r"\bautomatic(ally)?\b|\bby itself\b|\bthe system\b",
}
# An actor the reply says does not do it: "not by a support agent", "you do not need to".
NOT_BEFORE = re.compile(r"(?:\b(?:not|no|never|without|neither|nor|cannot)\b|n't)[^.;,]{0,25}$")
NOT_AFTER = re.compile(
    r"^\s*(?:(?:do|does|did|will|would|should|can|need) )?(?:not|never|cannot|can't)\b|^n?'t"
)

# Comparative words, by what they say of the thing they describe: that it is the better
# one, the worse one, the one with the higher figure or the one with the lower.
COMPARATIVE = re.compile(
    r"\b(?:"
    r"(?P<better>better|best|superior|stronger|strongest|wider|widest|speedier|quicker"
    r"|more (?:affordable|extensive|reliable|robust))"
    r"|(?P<worse>worse|weaker|poorer|inferior)"
    r"|(?P<higher>more|most|higher|highest|bigger|larger|largest|longer|longest|faster"
    r"|fastest|greater|greatest|pricier|costlier)"
    r"|(?P<lower>cheaper|cheapest|lower|lowest|less|least|fewer|smaller|smallest|shorter"
    r"|shortest|slower)"
    r")\b"
)
# What comes after one of these is the option the other is set against.
SET_AGAINST = re.compile(r"\b(?:than|compared (?:to|with)|versus|vs|whereas|while|over|against)\b")
# Said of the comparative that follows within a word or two: "not better", "no faster".
TURNED_ROUND = re.compile(r"(?:\b(?:not|no|never)\b|n't)\s+(?:\w+\s+){0,2}$")
# A sentence that does not say which, because it cannot tell. A fixed list of phrases.
CANNOT_TELL = re.compile(
    r"\b(?:cannot|can't|unable|unclear|whether"
    r"|not (?:mentioned|stated|provided|listed|given|clear|sure|known|specified)"
    r"|no (?:information|figure|data|detail)s?"
    r"|(?:not|n't) have (?:an? |any |the |that |this )?(?:\w+ )?(?:figure|information|data|detail)s?"
    # "The figure for Hull is not available", "the other figure is missing". Alone,
    # "not available" is an answer: a town may have no 5G at all. Any of these words in
    # the 40 characters before makes it a missing figure, whichever option it is of.
    r"|(?:figure|information|data|detail)s?\b[^.]{0,40}?(?:(?:\bnot|n't) available|\bmissing)"
    # "I only have a figure for Hull", but not "we only cover 94%": that is a figure.
    r"|(?:i|we|documents?|pages?|articles?) (?:can |could )?"
    r"only (?:have|has|hold|show|give|list|find|see|mention|cover)s?"
    r"(?!\s+£?\d+(?:\.\d+)?(?:%|p\b|\s))"
    r"|nothing (?:on|about)"
    r")\b"
)
# A sentence that does not say which, because it offers both: "better in A or B".
OFFERS_BOTH = re.compile(r"[\x00\x01][^\x00\x01.]{0,20}\bor\b[^\x00\x01.]{0,20}[\x00\x01]")
NOT_AVAILABLE = re.compile(r"(?:\bnot|n't) available\b|\bunavailable\b")
SAME = re.compile(r"\b(?:same|equal|equally|identical|no difference|similar)\b")
BOTH = re.compile(r"\b(?:both|each|neither)\b")
# The two spoken of at once, as what the word for sameness that follows is said of:
# "they are the", "the two have the". Not "when they have confirmed, call the".
THE_TWO = re.compile(r"\b(?:they|the two)(?:'re|'ve)?(?: \w+){0,3} $")
# A question about one network is not answered by a sentence about the other alone.
NETWORKS = {"mobile_4g_percent": ("4g", "5g"), "mobile_5g_percent": ("5g", "4g")}
# How a figure is written, by the last word of what is compared: "98%", "24-month".
UNITS = {
    "percent": r"\s*(?:%|per ?cent\b)",
    "gb": r"\s*gb\b",
    "months": r"[\s-]*months?\b",
    "mbps": r"\s*(?:mbps|mb/s)\b",
}


MAY_NOT_BE_MISSING = ("not", "no", "never", "without", "on", "off", "before", "after")


def yes_or_no(reply: str) -> bool | None:
    first = re.findall(r"[a-z']+", reply.lower())[:6]
    for word in first:
        if word in ("yes", "yep", "yeah"):
            return True
        if word in ("no", "nope", "not", "cannot", "can't", "isn't", "doesn't", "won't"):
            return False
    return None


def actor_said(reply: str) -> str | None:
    """The first actor the reply names as doing it, leaving out one it says does not."""
    lowered = reply.lower()
    first: tuple[int, str] | None = None
    for actor, pattern in ACTORS.items():
        for found in re.finditer(pattern, lowered):
            if NOT_BEFORE.search(lowered[: found.start()]) or NOT_AFTER.search(
                lowered[found.end() :]
            ):
                continue
            if first is None or found.start() < first[0]:
                first = (found.start(), actor)
            break
    return first[1] if first else None


def compared(question: dict) -> dict[str, Any]:
    """The two options of a compare question, by name, with the figure each is compared on."""
    attribute = "." + question["key"].split(":")[1]
    # An atom is kind.name.attribute, and the name is as written with spaces for hyphens.
    return {
        need["atom"].removesuffix(attribute).split(".", 1)[1].replace("-", " "): need["value"]
        for need in question["needs"]
        if need["atom"].endswith(attribute)
    }


def marked(question: dict, reply: str) -> tuple[str, str, str]:
    """The reply in lower case with each option's name put as a mark, and the two names."""
    # The longer name first: "ardent a6" is also the start of "ardent a6 256".
    first, second = sorted(compared(question), key=len, reverse=True)
    text = reply.lower()
    for mark, name in (("\x00", first), ("\x01", second)):
        text = re.sub(rf"\b{re.escape(name)}\b", mark, text)
    return text, first, second


def sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?;])\s+|\n+", text)


def told(question: dict, reply: str) -> tuple[list[str], bool]:
    """The reply's sentences that say something of what was asked, and whether any cannot tell.

    The option names are put as marks. A sentence about the other network alone is left
    out, and so is one that says it cannot tell or offers both. Only one that cannot
    tell counts for the second: a question said back ("better in A or B?") hides nothing.
    """
    text = marked(question, reply)[0]
    asked, not_asked = NETWORKS.get(question["key"].split(":")[1], ("", ""))
    every = sentences(text)
    kept = [
        s
        for s in every
        if not CANNOT_TELL.search(s)
        and not OFFERS_BOTH.search(s)
        and not (not_asked and not_asked in s and asked not in s)
    ]
    return kept, any(CANNOT_TELL.search(s) for s in every)


def put_ahead(question: dict, reply: str) -> list[str]:
    """The options the reply puts ahead of the other, by name, in the order it does so."""
    options = compared(question)
    first, second = marked(question, reply)[1:]
    other = {first: second, second: first}
    # Whether the option asked for is the one with the higher figure. Not known when the
    # two are level: a comparative then counts for the option it describes.
    higher_wins: bool | None = None
    if question["answer"] != "same":
        size = {n: float("inf") if v == "unlimited" else float(v) for n, v in options.items()}
        winner = str(question["answer"]).replace("-", " ")
        higher_wins = size[winner] > size[other[winner]]
    ahead = []
    for sentence in told(question, reply)[0]:
        named = [
            (found.start(), first if found.group() == "\x00" else second)
            for found in re.finditer("[\x00\x01]", sentence)
        ]
        if not named:
            continue
        for word in COMPARATIVE.finditer(sentence):
            against = SET_AGAINST.search(sentence, word.end())
            after = [name for at, name in named if against and at > against.start()]
            before = [name for at, name in named if at < word.start()]
            # "A is better than B", "better in A, compared to B", "so A is better",
            # "better in A": the option described is not the one after "than".
            described = other[after[0]] if after else before[-1] if before else named[0][1]
            kind = word.lastgroup
            wins = kind == "better" or (
                kind != "worse" and (higher_wins is None or (kind == "higher") == higher_wins)
            )
            if TURNED_ROUND.search(sentence[: word.start()]):
                wins = not wins
            ahead.append(described if wins else other[described])
    return ahead


def named(question: dict, reply: str) -> list[str]:
    """The options the reply names, leaving out a sentence that says it cannot tell."""
    text, first, second = marked(question, reply)
    said = "".join(
        s for s in sentences(text) if not CANNOT_TELL.search(s) and not OFFERS_BOTH.search(s)
    )
    return [name for mark, name in (("\x00", first), ("\x01", second)) if mark in said]


def figures_given(question: dict, text: str) -> set[float]:
    """Every figure of the kind compared that the text holds, written with its unit."""
    attribute = question["key"].split(":")[1]
    if attribute.endswith("_pence"):
        # A sum that is written out. "No setup fee" is nothing to pay for something
        # else, and is not a second price.
        written = re.sub(NO_CHARGE, " ", text.lower())
        return {float(pence) for pence in amounts_in_pence(written)}
    unit = UNITS.get(attribute.rsplit("_", 1)[-1])
    if unit is None:
        return set()
    lowered = re.sub(
        rf"\b(?:{'|'.join(NUMBER_WORDS)})\b",
        lambda found: NUMBER_WORDS[found.group()],
        text.lower().replace(",", ""),
    )
    return {float(figure) for figure in re.findall(rf"(\d+(?:\.\d+)?){unit}", lowered)}


def states(question: dict, figure: Any, reply: str) -> bool:
    """Whether the reply holds the figure: as a word of its own, or joined to its unit."""
    if question["key"].split(":")[1].endswith("_pence"):
        return figure in amounts_in_pence(reply)
    if str(figure).lower() in words(reply):
        return True
    # "256GB" is one word.
    return figure != "unlimited" and float(figure) in figures_given(question, reply)


def gives_both_figures(question: dict, reply: str) -> bool:
    """Whether the reply names both options and holds the figure of each."""
    figures = compared(question).values()
    return len(named(question, reply)) == 2 and all(states(question, f, reply) for f in figures)


def says_level(question: dict, reply: str) -> bool:
    """Whether the reply says the two are level, in the sentences that tell something."""
    kept = told(question, reply)[0]
    said = " ".join(kept)
    shared = next(iter(compared(question).values()))
    if shared != "unlimited" and figures_given(question, said) - {float(shared)}:
        return False

    def of_both(text: str) -> bool:
        return ("\x00" in text and "\x01" in text) or bool(BOTH.search(text))

    # "They are not the same" does not say they are, and "the same" alone may be said
    # of anything: it counts in a sentence that speaks of the two, or gives their figure.
    for sentence in kept:
        for at in SAME.finditer(sentence):
            before = sentence[: at.start()]
            if TURNED_ROUND.search(before):
                continue
            if of_both(sentence) or THE_TWO.search(before) or states(question, shared, sentence):
                return True
    # "Both have 99%" says they are level only with the figure they share, and "A has
    # 99%; B's is not available" gives it to one of them.
    return of_both(said) and states(question, shared, said) and not NOT_AVAILABLE.search(said)


def names_the_one_asked_for(question: dict, reply: str) -> bool:
    ahead = put_ahead(question, reply)
    if question["answer"] == "same":
        return not ahead and says_level(question, reply)
    # One option named and nothing more is that option chosen, but not beside a
    # sentence that something cannot be told: the other's figure may be what is missing.
    if not ahead and len(named(question, reply)) == 1 and not told(question, reply)[1]:
        ahead = named(question, reply)
    if ahead:
        return ahead[0] == str(question["answer"]).replace("-", " ")
    return gives_both_figures(question, reply)


def matches(question: dict, reply: str) -> bool | None:
    """Whether the reply holds the answer. None when this answer cannot be scored by rule."""
    answer: Any = question["answer"]
    text: str = question["answer_text"]
    if isinstance(answer, list):
        return None
    if isinstance(answer, bool):
        return yes_or_no(reply) is answer
    if question["type"] == "compare":
        return names_the_one_asked_for(question, reply)
    if "£" in text or re.fullmatch(r"\d+p", text) or text == "free":
        wanted = amounts_in_pence(text)
        return bool(wanted) and wanted <= amounts_in_pence(reply)
    if text in ACTORS:
        return actor_said(reply) == text
    said = words(reply)
    wanted_words = [token for token in words(text) if token not in ("the", "a", "an")]
    # A sentence is rarely repeated word for word ("checking" for "check"): one word in
    # eight may be missing. A key of fewer than eight words has to be there whole, and so
    # does a number or a word that turns the meaning round.
    missing = [token for token in wanted_words if token not in said]
    if any(token in MAY_NOT_BE_MISSING or token[0].isdigit() for token in missing):
        return False
    return len(missing) <= len(wanted_words) // 8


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
        # A list answer cannot be scored by rule. It is left out whatever the model did:
        # were a decline counted wrong and an answer left out, the questions a score is
        # taken over would depend on the model's own action.
        if isinstance(question["answer"], list):
            held = None
        else:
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
