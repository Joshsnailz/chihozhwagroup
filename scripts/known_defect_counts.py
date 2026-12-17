"""Count how far each known defect of the built data reaches.

The knowledge base and the question sets are built by code from the facts. Reading them
has shown six places where what was built is wrong or misleads. They are left in the
data, so that no run has to be made again, and stated as limits. This counts, from the
facts, the knowledge base and the question files, the pages and the questions each one
touches, so that a result can be stated with the size of the defect beside it, and
given a second time with those questions left out: the ids of the development
questions each rule picks out are in the output.

    uv run python scripts/known_defect_counts.py

    uv run python scripts/known_defect_counts.py --out data/known-defects.json

Every count is worked out from the data by a rule, given here and again in the output.
One question is listed by its id, and is marked as listed.

1. Phone totals. The facts say a phone is paid for upfront or by instalments, and the
   instalments add up to the upfront price. The questions counted are those whose
   answer key's id starts `device-total:`. For a development question the key's value
   is looked at too: whether it is the upfront price plus every instalment. The pages
   counted are those whose text has a sentence of the form "costs £396 upfront, then
   £11 a month for 36 months".

2. Trips. An answer key `trip:<country>:<plan>:<days>` is the daily roaming rate of the
   country's zone for every day, or nothing where the plan includes the zone. A roaming
   add-on covers a number of days in that zone for one price, on the plans that can
   take it; one that does not say how many days it lasts is left out. A question is
   counted where the cheapest way to cover every day of the trip costs less than its
   key. The cheapest way is any number of the add-ons the plan can take, each covering
   its days in a row, with the daily rate for each day none of them covers; an add-on
   may be bought for fewer days than it lasts. This is the rule because the question
   asks what roaming will cost, and the key is too high wherever any cheaper way
   exists. A narrower rule is counted beside it: an add-on is bought only for whole
   periods that fit in the trip, and the days left over are at the daily rate. The two
   differ where an add-on that lasts longer than the trip still costs less than the
   daily rate for it.

3. Calls to a country the facts do not list. The policy `unlisted-countries` gives a
   price a minute and a price a text for such a country, and questions with keys
   `unknown-country:<name>` are all labelled to decline. A row holds no field that says
   which of the generator's wordings it is. So a development row's wording before
   styling is set beside each of the generator's wordings for an unknown country with
   the name filled in, and it is counted where that wording asks a price the policy
   gives (`PRICED_BY_POLICY`). A held-out question's wording is not read, so for the
   held-out split only the questions with such a key are counted, and how many of them
   ask a price is not worked out.

4. A question labelled as outside what the agent covers that a policy answers. No rule
   is given for this. Whether a policy covers what a question asks is a matter of what
   the two mean, and matching their words does not settle it. The one known case is
   listed by its id (`LISTED_OUT_OF_SCOPE`) with the policy that answers it. For it the
   output says whether the question is in the file, what the facts hold of the policy,
   and how many current pages state it. The other questions of the kind are counted
   and not checked.

5. Current pages with no date. A page has one current copy and may have out-of-date
   copies: the manifest names a copy by the page's name and six characters, and marks
   each copy current or stale. A copy shows a date when its text, read as the search
   reads it, has "Last updated" or "Published" followed by a day, a month's name and a
   year. A date in the body of a page, such as the day an offer starts, is not the
   page's own date and is not counted. Pages with both kinds of copy are counted in
   four cells: whether the current copy shows a date, and whether any out-of-date copy
   does. The prompt tells the model to use the later date of two documents that
   disagree, which misleads where only the out-of-date copy has one. Beside the cells:
   the pages where both are dated and an out-of-date copy shows a date no earlier than
   the current copy's, and the copies whose date is not the one the manifest records.

6. Offer end dates. A promotion's end date in the facts is the last day it can be
   taken up, and the discount then runs for its own number of months. A page that gives
   the length, the start and the end side by side reads as if the discount stops at the
   end date. The pages counted are those the manifest says state a promotion's
   `discount_months`, `starts_on` and `ends_on`, and of those the pages where the
   length runs past the end: the day before the same day of the month, that many months
   after the start, is later than the end date.

Questions that rest on a page defect (5 and 6) are counted for the development split
alone, since it takes the facts a question needs, which are not read for a held-out
question. For 5, a question is counted under a cell where the current copy of a page in
it states a fact the question needs with the value it needs, and counted again, more
narrowly, where an out-of-date copy of that page gives another value for that fact. It
is counted once more under any of the four, since one fact is on many pages. For 6, a
question is counted where a page whose length runs past the end states a fact it needs,
and more narrowly where that fact is the promotion's length, start or end.

Leaving questions out. Four of these sets are questions whose answer key or label is
known to be wrong, or not the only right answer: phone totals (1), trips that are
cheaper by the cheapest way (2), questions on a country the facts do not list that ask
a price the policy gives (3), and the out-of-scope question listed by its id (4), where
the file holds it in the development split with an out-of-scope key. `to_leave_out`
gives them, worked out from the facts and the question file as they are when it is
asked, so that a result can be given a second time without them (`compare_runs.py
--without-known-defects`, and the report). A development question is picked by all
four. A held-out question is picked only by the two that take nothing but its answer
key's id, phone totals and trips, since the third takes a question's wording and the
fourth a reading of it. The same two can be applied alone to the development split, so
that a development figure can be set beside a held-out one. No answer key starts in
two of these ways, so no question is picked twice and the counts by rule add up. The
page defects (5 and 6) leave no question out: there the answer key is right, and it is
the pages that mislead.

Held-out questions. A held-out row is cut down as it is read to its id, answer key id,
type, what is expected and its subsets: its wording, its answer and the facts it rests
on are dropped before anything is counted. The output holds no question as it was
asked: the generator's wordings for an unknown country are named with the name left
out. Ids are listed for development questions only, and no held-out answer key is
listed, since the key of an out-of-scope question holds its wording.

The facts given have to be the ones the knowledge base and the question files were
built from, and every page has to be the file the manifest was written with. The
output is not written over an earlier one, and with `--out` this code has to be at a
commit with nothing changed, so the counts can be worked out again.
"""

import argparse
import calendar
import datetime as dt
import hashlib
import importlib.metadata
import json
import platform
import re
from collections import Counter
from pathlib import Path

from chihozhwagroup.config import data_path
from chihozhwagroup.facts import Facts, load_all
from chihozhwagroup.kb import long_date
from chihozhwagroup.mockdata import facts_hash
from chihozhwagroup.provenance import commit, file_hash, kb_inputs
from chihozhwagroup.questions import UNKNOWN
from chihozhwagroup.retrieval import read_document

QUESTION_FILES = ("data/questions/generation.jsonl", "data/questions/retrieval.jsonl")
SPLITS = ("development", "held_out")
# What is kept of a row as it is read. Of a held-out row: nothing of its wording, its
# answer or the facts it rests on.
OF_A_HELD_OUT_ROW = ("id", "split", "key", "type", "expected", "subsets")
OF_A_DEVELOPMENT_ROW = (*OF_A_HELD_OUT_ROW, "plain", "answer", "needs")
# What every row has to have, and a development row its answer as well. A file of
# retrieval questions has no plain wording, so that is not asked for.
NEEDED_OF_A_ROW = ("id", "split", "key")
NOT_READ = "not worked out: it takes a held-out question's {what}, which is not read"

MONEY = r"(?:£\d+(?:\.\d\d)?|\d+p)"
BOTH_PRICES = re.compile(rf"costs {MONEY} upfront, then {MONEY} a month for \d+ months?")
UNLISTED = "unlisted-countries"
# The generator's wordings for a country the facts do not list that ask a price the
# policy gives, each with the parameter of the policy that gives it.
PRICED_BY_POLICY = {"How much a minute is a call to {n}?": "pence_per_minute"}
# Labelled as outside what the agent covers, and answered by a policy. Found by reading
# and listed by hand: no rule finds these.
LISTED_OUT_OF_SCOPE = ({"id": "q-13c60356a749", "policy": "annual-price-rise"},)
COPY = re.compile(r"(.+)-[0-9a-f]{6}")
# Markdown puts the line between underscores, which a word boundary does not see.
DATED = re.compile(r"(?<![A-Za-z])(?:Last updated|Published) (\d{1,2} [A-Z][a-z]+ \d{4})(?!\d)")
CELLS = {
    (False, True): "out_of_date_copy_dated_and_current_copy_not",
    (True, True): "both_dated",
    (True, False): "current_copy_dated_and_out_of_date_copy_not",
    (False, False): "neither_dated",
}
ANY_CELL = "any_of_the_four"
OFFER_FACTS = ("discount_months", "starts_on", "ends_on")

RULES = {
    "phone_totals": (
        "Questions: the answer key's id starts 'device-total:'. Pages: the text has "
        "'costs <price> upfront, then <price> a month for <n> months'."
    ),
    "trips": (
        "Questions with an answer key 'trip:<country>:<plan>:<days>' where the cheapest "
        "way to cover every day costs less than the key (the zone's daily rate for every "
        "day, or nothing where the plan includes the zone). The cheapest way: any number "
        "of the roaming add-ons for the zone that the plan can take, each covering its "
        "days in a row, and the daily rate for each day not covered; an add-on may be "
        "bought for fewer days than it lasts. Beside it, whole periods: an add-on is "
        "bought only for whole periods that fit in the trip, the days left over at the "
        "daily rate."
    ),
    "unlisted_countries": (
        "Development questions with an answer key 'unknown-country:<name>' whose wording "
        "before styling is one of the generator's wordings that ask a price the policy "
        f"'{UNLISTED}' gives, with the name filled in. Held-out: the questions with such "
        "a key, whatever they ask."
    ),
    "out_of_scope": (
        "No rule. The known case is listed by its id with the policy that answers it. "
        "The other questions with an answer key 'out-of-scope:...' are counted and not "
        "checked."
    ),
    "undated_current_pages": (
        "Pages with one current copy and at least one out-of-date copy, by the "
        "manifest. A copy shows a date when its text has 'Last updated' or 'Published' "
        "followed by a day, a month's name and a year. The out-of-date side is dated "
        "when any out-of-date copy is. Questions (development): the current copy of a "
        "page in the cell states a fact the question needs with the value it needs; "
        "more narrowly, an out-of-date copy of that page also gives another value for "
        "that fact. In the narrow count the out-of-date copy that gives another value "
        "need not be the one that shows a date, and a value that is a list is compared "
        "whole, so a list changed in an item the question does not turn on counts too."
    ),
    "offer_end_dates": (
        "Pages the manifest says state a promotion's discount_months, starts_on and "
        "ends_on. The length runs past the end when the day before the same day of the "
        "month, discount_months after starts_on, is later than ends_on. Questions "
        "(development): a page where it does states a fact the question needs with the "
        "value it needs; more narrowly, that fact is the promotion's length, start or "
        "end."
    ),
}
# The questions left out when a result is given a second time, each set with its rule.
# The rules that take nothing but an answer key's id come first.
LEAVE_OUT = {
    "phone_totals": "The answer key's id starts 'device-total:'.",
    "trips_cheaper_by_the_cheapest_way": (
        "An answer key 'trip:<country>:<plan>:<days>' where the cheapest way to cover "
        "every day costs less than the key: any number of the roaming add-ons the plan "
        "can take, and the daily rate for each day none of them covers."
    ),
    "unlisted_countries_asking_a_price": (
        "An answer key 'unknown-country:<name>' and a wording before styling that is one "
        f"of the generator's wordings asking a price the policy '{UNLISTED}' gives."
    ),
    "out_of_scope_listed_by_hand": (
        "No rule: the question listed by its id as answered by a policy, where the file "
        "holds it with an answer key 'out-of-scope:...'."
    ),
}
BY_KEY_ID_ALONE = ("phone_totals", "trips_cheaper_by_the_cheapest_way")
# How a figure with those questions left out is to be read, wherever one is given.
SECOND_FIGURE = (
    "A second figure, with the questions left out whose answer key or label is known "
    "to be wrong, or not the only right answer. The questions were picked by rules from "
    "the facts and the question file, with one more listed by hand where every rule is "
    "applied, and not from any reply, so which are left out does not depend on what a "
    "run said. The defects were found "
    "by reading replies marked wrong, so other keys may be wrong that nobody has read, "
    "and this is a sensitivity reading and not a corrected score. The first figure, on "
    "every question, is the headline and the one the acceptance rule uses. Nothing is "
    "decided on this one, and no target of the design is called met on it."
)
READ_WITH = (
    (
        "Each count says how far a defect of the data reaches: the questions or pages a "
        "rule picks out. It does not say how many replies were marked wrongly because "
        "of it."
    ),
    (
        "A question can be counted under more than one defect, and under more than one "
        "cell of one defect, so the counts are not to be added up."
    ),
    (
        "A held-out row is cut down as it is read to its id, answer key id, type, what "
        "is expected and its subsets. Counts that take a question's wording, its answer "
        "or the facts it needs are given for the development split alone."
    ),
    (
        "The out-of-scope question is listed by hand and not found by a rule, so there "
        "may be others of its kind that nobody has read."
    ),
    (
        "Gold and blind-labelled questions are subsets of the generation file. A file "
        "that marks no subsets has none of either."
    ),
)


def read_questions(path: Path) -> list[dict]:
    """A question file's rows, each cut down as it is read to the fields counted from."""
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in filter(str.strip, handle):
            row = json.loads(line)
            development = row.get("split") == "development"
            needed = (*NEEDED_OF_A_ROW, *(("answer",) if development else ()))
            lacks = [name for name in needed if name not in row]
            if lacks:
                raise SystemExit(
                    f"A row of {path.name} has no {', '.join(lacks)}, so it is not a "
                    "question file these counts can be made from."
                )
            kept = OF_A_DEVELOPMENT_ROW if development else OF_A_HELD_OUT_ROW
            rows.append({name: row[name] for name in kept if name in row})
    return rows


def counted(rows: list[dict]) -> dict:
    """How many questions, on how many answer keys, and how many are gold or blind-labelled."""
    return {
        "questions": len(rows),
        "answer_keys": len({row["key"] for row in rows}),
        "gold": sum(1 for row in rows if "gold" in row.get("subsets", ())),
        "gold_blind": sum(1 for row in rows if "gold_blind" in row.get("subsets", ())),
    }


def of_split(rows: list[dict], split: str) -> list[dict]:
    return [row for row in rows if row["split"] == split]


def by_split(rows: list[dict]) -> dict:
    """The count for each split, with the ids of the development questions."""
    found = {split: counted(of_split(rows, split)) for split in SPLITS}
    found["development"]["ids"] = sorted(row["id"] for row in of_split(rows, "development"))
    return found


def named(key: str) -> str:
    """What an answer key's id names after its kind: `device-total:kestrel-k3`."""
    return key.split(":", 1)[1]


# 1. Phone totals


def phone_total_pages(records: list[dict], texts: dict[str, str]) -> dict:
    found = [record for record in records if BOTH_PRICES.search(texts[record["path"]])]
    return {
        "printing_both_prices": len(found),
        "by_status": dict(sorted(Counter(record["status"] for record in found).items())),
        "by_family": dict(sorted(Counter(record["family"] for record in found).items())),
    }


def on_phone_totals(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["key"].startswith("device-total:")]


def phone_total_questions(rows: list[dict], areas: list[Facts]) -> dict:
    devices = {device.id: device for facts in areas for device in facts.devices}

    def adds_both(row: dict) -> bool:
        device = devices.get(named(row["key"]))
        if device is None:
            return False
        instalments = device.monthly_instalment_pence * device.instalment_months
        return row["answer"] == device.upfront_price_pence + instalments

    on_keys = on_phone_totals(rows)
    found = by_split(on_keys)
    found["development"]["key_is_the_upfront_price_plus_the_instalments"] = sum(
        1 for row in of_split(on_keys, "development") if adds_both(row)
    )
    found["held_out"]["key_is_the_upfront_price_plus_the_instalments"] = NOT_READ.format(
        what="answer"
    )
    return found


# 2. Trips


def cheapest(days: int, daily: int, passes: list[tuple[int, int]]) -> int:
    """The least that covers every day of a trip: a day at the daily rate, or an add-on,
    given as its price and the days it lasts, that ends on that day or runs past it."""
    least = [0]
    for day in range(1, days + 1):
        ways = [least[day - 1] + daily]
        ways += [least[max(0, day - lasts)] + price for price, lasts in passes]
        least.append(min(ways))
    return least[days]


def whole_periods(days: int, daily: int, passes: list[tuple[int, int]]) -> int:
    """The least where one add-on is bought only for the whole periods that fit in the
    trip, and the days left over are at the daily rate."""
    # An add-on that lasts longer than the trip fits in it no times, which is every day
    # at the daily rate.
    ways = [(days // lasts) * price + (days % lasts) * daily for price, lasts in passes]
    return min([days * daily, *ways])


def trip_costs(keys: set[str], areas: list[Facts]) -> dict[str, dict[str, int]]:
    """For each trip key: what the key holds, and the least by each of the two rules."""
    zone_of = {
        country: zone
        for facts in areas
        for zone in facts.roaming_zones
        for country in zone.countries
    }
    plans = {plan.id: plan for facts in areas for plan in facts.plans}
    # A roaming add-on that says how many days it lasts. One that does not is no way to
    # pay for a number of days.
    passes_of = [
        (add_on.roaming_zone, add_on.eligible_plans, add_on.price_pence, add_on.valid_days)
        for facts in areas
        for add_on in facts.add_ons
        if add_on.roaming_zone and add_on.valid_days
    ]
    costs = {}
    for key in sorted(keys):
        country, plan_id, length = named(key).rsplit(":", 2)
        if country not in zone_of or plan_id not in plans or not length.isdigit():
            raise SystemExit(
                f"The answer key {key} is not a country in a roaming zone, a plan in the "
                "facts and a number of days."
            )
        zone, plan, days = zone_of[country], plans[plan_id], int(length)
        if zone.id in plan.included_roaming_zones:
            costs[key] = {"key_pence": 0, "cheapest_pence": 0, "whole_periods_pence": 0}
            continue
        passes = [
            (price, lasts)
            for zone_id, eligible, price, lasts in passes_of
            if zone_id == zone.id and plan_id in eligible
        ]
        costs[key] = {
            "key_pence": zone.daily_rate_pence * days,
            "cheapest_pence": cheapest(days, zone.daily_rate_pence, passes),
            "whole_periods_pence": whole_periods(days, zone.daily_rate_pence, passes),
        }
    return costs


def on_trips(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["key"].startswith("trip:")]


def cheaper_trips(rows: list[dict], areas: list[Facts], rule: str = "cheapest_pence") -> list[dict]:
    """The questions on a trip that costs less by the rule than its key holds."""
    trips = on_trips(rows)
    costs = trip_costs({row["key"] for row in trips}, areas)
    return [row for row in trips if costs[row["key"]][rule] < costs[row["key"]]["key_pence"]]


def trip_questions(rows: list[dict], areas: list[Facts]) -> dict:
    trips = on_trips(rows)
    costs = trip_costs({row["key"] for row in trips}, areas)
    by_mix = cheaper_trips(rows, areas)
    found = {
        "with_a_trip_key": {split: counted(of_split(trips, split)) for split in SPLITS},
        "roaming_is_in_the_plan": {
            split: counted([r for r in of_split(trips, split) if not costs[r["key"]]["key_pence"]])
            for split in SPLITS
        },
        "cheaper_by_the_cheapest_way": by_split(by_mix),
        "cheaper_by_whole_periods": by_split(cheaper_trips(rows, areas, "whole_periods_pence")),
    }
    development = of_split(trips, "development")
    found["with_a_trip_key"]["development"]["key_is_the_daily_total_worked_out_here"] = sum(
        1 for row in development if row["answer"] == costs[row["key"]]["key_pence"]
    )
    found["with_a_trip_key"]["held_out"]["key_is_the_daily_total_worked_out_here"] = (
        NOT_READ.format(what="answer")
    )
    # A key's cost is its question's answer, so the key of a blind-labelled question is
    # counted and not listed.
    blind = {
        row["key"]
        for row in of_split(by_mix, "development")
        if "gold_blind" in row.get("subsets", ())
    }
    listed = sorted({row["key"] for row in of_split(by_mix, "development")} - blind)
    found["cheaper_by_the_cheapest_way"]["development"] |= {
        "answer_keys_listed": [{"answer_key": key} | costs[key] for key in listed],
        "answer_keys_of_blind_labelled_questions_not_listed": len(blind),
    }
    return found


# 3 and 4. Questions to decline that a policy answers


def policy_held(policy_id: str, areas: list[Facts], records: list[dict]) -> dict:
    """What the facts hold of a policy, and how many current pages state each of its
    values as it is today."""
    policy = next((p for facts in areas for p in facts.policies if p.id == policy_id), None)
    if policy is None:
        return {"id": policy_id, "in_the_facts": False}
    stating = Counter(
        state["atom"]
        for record in records
        if record["status"] == "current"
        for state in record["states"]
        if state["true_today"]
    )
    return {
        "id": policy_id,
        "in_the_facts": True,
        "name": policy.name,
        "parameters": dict(policy.parameters),
        "current_pages_stating_each": {
            name: stating[f"policy.{policy_id}.{name}"] for name in policy.parameters
        },
    }


def priced_wordings(policy: dict) -> list[str]:
    """The generator's wordings for an unknown country that ask a price the policy gives."""
    strangers = [wording for wording in PRICED_BY_POLICY if wording not in UNKNOWN["country"][1]]
    if strangers:
        raise SystemExit(
            f"The generator no longer has the wording {strangers[0]!r} for an unknown "
            "country, so which questions ask a price cannot be told by it."
        )
    return [
        wording
        for wording, parameter in PRICED_BY_POLICY.items()
        if parameter in policy.get("parameters", {})
    ]


def wording_of(row: dict) -> str:
    """Which of the generator's wordings a development question on an unknown country is."""
    if "plain" not in row:
        raise SystemExit(
            f"The question {row['id']} on {row['key']} has no plain wording, so "
            "which unknown-country questions ask a price cannot be told."
        )
    wordings = UNKNOWN["country"][1]
    fits = [w for w in wordings if w.format(n=named(row["key"])) == row["plain"]]
    return fits[0] if fits else "another wording"


def on_unknown_countries(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["key"].startswith("unknown-country:")]


def asking_a_price(rows: list[dict], policy: dict) -> list[dict]:
    """The development questions on an unknown country that ask a price the policy gives."""
    priced = priced_wordings(policy)
    development = of_split(on_unknown_countries(rows), "development")
    return [row for row in development if wording_of(row) in priced]


def unlisted_country_questions(rows: list[dict], policy: dict) -> dict:
    found = by_split(asking_a_price(rows, policy))
    on_keys = on_unknown_countries(rows)
    development = of_split(on_keys, "development")
    asked = {row["id"]: wording_of(row) for row in development}
    return {
        "with_an_unknown_country_key": {
            "development": counted(development)
            | {"by_wording": dict(sorted(Counter(asked.values()).items()))},
            "held_out": counted(of_split(on_keys, "held_out"))
            | {"by_wording": NOT_READ.format(what="wording")},
        },
        "asks_a_price_the_policy_gives": {
            "development": found["development"],
            "held_out": NOT_READ.format(what="wording"),
        },
    }


def listed_out_of_scope(rows: list[dict]) -> list[dict]:
    """The questions listed by hand that the file holds with an out-of-scope key."""
    listed = {case["id"] for case in LISTED_OUT_OF_SCOPE}
    return [row for row in rows if row["id"] in listed and row["key"].startswith("out-of-scope:")]


def out_of_scope_questions(rows: list[dict], areas: list[Facts], records: list[dict]) -> dict:
    by_id = {row["id"]: row for row in rows}
    listed = []
    for case in LISTED_OUT_OF_SCOPE:
        row = by_id.get(case["id"])
        entry: dict = {"id": case["id"], "listed_by_hand_not_found_by_a_rule": True}
        entry["in_this_file"] = row is not None
        if row is not None:
            same_key = [other for other in rows if other["key"] == row["key"]]
            entry |= {name: row.get(name) for name in ("split", "type", "expected", "subsets")}
            entry["questions_with_its_answer_key"] = {
                split: len(of_split(same_key, split)) for split in SPLITS
            }
        entry["answered_by_policy"] = policy_held(case["policy"], areas, records)
        listed.append(entry)
    on_keys = [row for row in rows if row["key"].startswith("out-of-scope:")]
    return {
        "with_an_out_of_scope_key": {split: counted(of_split(on_keys, split)) for split in SPLITS},
        "listed": listed,
    }


# 5. Current pages with no date


def date_shown(text: str) -> dt.date | None:
    """The date a page gives as its own, or None where it gives none."""
    found = DATED.search(text)
    if found is None:
        return None
    try:
        return dt.datetime.strptime(found[1], "%d %B %Y").date()
    except ValueError:
        return None


def copies(records: list[dict]) -> dict[str, list[dict]]:
    """The copies of each page, by the page's name."""
    pages: dict[str, list[dict]] = {}
    for record in records:
        name = COPY.fullmatch(record["doc_id"])
        if name is None:
            raise SystemExit(
                f"{record['doc_id']} is not a page's name and six characters, so which "
                "page it is a copy of cannot be told."
            )
        pages.setdefault(name[1], []).append(record)
    return pages


def dates_shown(records: list[dict], texts: dict[str, str]) -> dict[str, dt.date | None]:
    return {record["path"]: date_shown(texts[record["path"]]) for record in records}


def in_cells(
    records: list[dict], dates: dict[str, dt.date | None]
) -> dict[str, list[tuple[dict, list]]]:
    """The pages with a current copy and an out-of-date one, as (current copy, the
    out-of-date copies), under the cell each falls in."""
    cells: dict[str, list[tuple[dict, list]]] = {name: [] for name in CELLS.values()}
    for name, versions in copies(records).items():
        current = [record for record in versions if record["status"] == "current"]
        old = [record for record in versions if record["status"] != "current"]
        if len(current) > 1:
            raise SystemExit(f"The page {name} has {len(current)} current copies.")
        if not current or not old:
            continue
        dated = dates[current[0]["path"]] is not None
        old_dated = any(dates[record["path"]] is not None for record in old)
        cells[CELLS[dated, old_dated]].append((current[0], old))
    return cells


def undated_pages(
    records: list[dict], dates: dict[str, dt.date | None], cells: dict[str, list[tuple[dict, list]]]
) -> dict:
    pages = copies(records)
    families: dict[str, Counter] = {}
    for cell, found in cells.items():
        for current, _ in found:
            families.setdefault(current["family"], Counter())[cell] += 1

    def no_earlier(current: dict, old: list[dict]) -> bool:
        """Whether an out-of-date copy shows the current copy's date or a later one."""
        shown = [date for record in old if (date := dates[record["path"]]) is not None]
        own = dates[current["path"]]
        return own is not None and max(shown) >= own

    return {
        "with_a_current_and_an_out_of_date_copy": sum(len(found) for found in cells.values()),
        "out_of_date_copies_of_them": sum(len(old) for found in cells.values() for _, old in found),
        "by_date_shown": {cell: len(found) for cell, found in cells.items()},
        "both_dated_and_an_out_of_date_copy_shows_no_earlier_date": sum(
            1 for current, old in cells["both_dated"] if no_earlier(current, old)
        ),
        "by_family": {
            family: {cell: counts[cell] for cell in CELLS.values()}
            for family, counts in sorted(families.items())
        },
        "with_a_current_copy_alone": sum(
            1 for versions in pages.values() if all(r["status"] == "current" for r in versions)
        ),
        "with_out_of_date_copies_alone": sum(
            1 for versions in pages.values() if all(r["status"] != "current" for r in versions)
        ),
        "copies_whose_date_is_not_the_one_in_the_manifest": sum(
            1 for record in records if dates[record["path"]] != as_date(record.get("shows_date"))
        ),
    }


def as_date(value: str | None) -> dt.date | None:
    return dt.date.fromisoformat(value) if value else None


def fits(state: dict, need: dict, same: bool = True) -> bool:
    """Whether a page states a fact with the value a question needs (or, with `same`
    off, with another value), where it covers the item the question turns on. A list is
    compared whole."""
    covers = state["part"] is None or need["item"] in state["part"]
    return covers and (state["value"] == need["value"]) is same


def needs_of(row: dict) -> list[dict]:
    """The facts a question needs that a page can state. The date of a change is given
    only by an announcement, so a need for one is left out."""
    return [need for need in row.get("needs", []) if not need["announced"]]


def undated_page_questions(rows: list[dict], cells: dict[str, list[tuple[dict, list]]]) -> dict:
    # For each fact: the cell, what the current copy states, and what the out-of-date
    # copies of the same page state of that fact.
    by_fact: dict[str, list[tuple[str, dict, list[dict]]]] = {}
    for cell, found in cells.items():
        for current, old in found:
            earlier: dict[str, list[dict]] = {}
            for record in old:
                for state in record["states"]:
                    earlier.setdefault(state["atom"], []).append(state)
            for state in current["states"]:
                entry = (cell, state, earlier.get(state["atom"], []))
                by_fact.setdefault(state["atom"], []).append(entry)
    stated: dict[str, list[dict]] = {cell: [] for cell in (*cells, ANY_CELL)}
    disagreed: dict[str, list[dict]] = {cell: [] for cell in (*cells, ANY_CELL)}
    for row in of_split(rows, "development"):
        on_current: set[str] = set()
        on_both: set[str] = set()
        for need in needs_of(row):
            for cell, state, in_old_copies in by_fact.get(need["atom"], []):
                if not fits(state, need):
                    continue
                on_current.add(cell)
                if any(fits(other, need, same=False) for other in in_old_copies):
                    on_both.add(cell)
        for cell in (*on_current, *([ANY_CELL] if on_current else [])):
            stated[cell].append(row)
        for cell in (*on_both, *([ANY_CELL] if on_both else [])):
            disagreed[cell].append(row)
    return {
        "development": {
            cell: {
                "the_current_copy_states_a_fact_it_needs": counted(stated[cell]),
                "and_an_out_of_date_copy_gives_another_value": counted(disagreed[cell])
                | {"ids": sorted(row["id"] for row in disagreed[cell])},
            }
            for cell in (*cells, ANY_CELL)
        },
        "held_out": NOT_READ.format(what="needed facts"),
    }


# 6. Offer end dates


def months_on(day: dt.date, months: int) -> dt.date:
    """The same day of the month that many months later, or the last day of that month
    where it has no such day."""
    year, month = divmod(day.year * 12 + day.month - 1 + months, 12)
    return dt.date(year, month + 1, min(day.day, calendar.monthrange(year, month + 1)[1]))


def offers_stated(record: dict) -> dict[str, dict]:
    """The promotions whose length, start and end a page states, each with those and the
    last day the discount would run to if it began on the start date."""
    stated = {state["atom"]: state["value"] for state in record["states"]}
    promotions = sorted({a.split(".")[1] for a in stated if a.startswith("promotion.")})
    found = {}
    for promotion in promotions:
        atoms = [f"promotion.{promotion}.{name}" for name in OFFER_FACTS]
        if any(atom not in stated for atom in atoms):
            continue
        months = int(stated[atoms[0]])
        start, end = (dt.date.fromisoformat(stated[atom]) for atom in atoms[1:])
        last = months_on(start, months) - dt.timedelta(days=1)
        found[promotion] = {
            "discount_months": months,
            "starts_on": start.isoformat(),
            "ends_on": end.isoformat(),
            "discount_would_run_to": last.isoformat(),
            "runs_past_the_end": last > end,
        }
    return found


def printed(offer: dict, text: str) -> bool:
    """Whether a page's text has the length, the start and the end as they are written."""
    dates = [long_date(dt.date.fromisoformat(offer[name])) for name in ("starts_on", "ends_on")]
    length = re.search(rf"\b{offer['discount_months']} months?\b", text)
    return length is not None and all(date in text for date in dates)


def tally(records: list[dict]) -> dict:
    return {
        "pages": len(records),
        "by_status": dict(sorted(Counter(record["status"] for record in records).items())),
        "by_family": dict(sorted(Counter(record["family"] for record in records).items())),
    }


def offer_pages(records: list[dict], texts: dict[str, str]) -> tuple[dict, list[dict]]:
    """The count of pages, and the pages whose length runs past the end."""
    stating = [(record, offers_stated(record)) for record in records]
    stating = [(record, offers) for record, offers in stating if offers]
    past = [
        record
        for record, offers in stating
        if any(offer["runs_past_the_end"] for offer in offers.values())
    ]
    # An out-of-date copy may state other dates, so a promotion is counted by what is stated.
    as_stated = Counter(
        (promotion, json.dumps(offer))
        for _, offers in stating
        for promotion, offer in offers.items()
    )
    found = {
        "stating_a_length_a_start_and_an_end": tally([record for record, _ in stating]),
        "where_the_length_runs_past_the_end": tally(past),
        "not_printed_as_the_manifest_states": sum(
            1
            for record, offers in stating
            if not all(printed(offer, texts[record["path"]]) for offer in offers.values())
        ),
        "by_promotion": [
            {"promotion": promotion} | json.loads(offer) | {"pages": pages}
            for (promotion, offer), pages in sorted(as_stated.items())
        ],
    }
    return found, past


def offer_questions(rows: list[dict], past: list[dict]) -> dict:
    by_fact: dict[str, list[dict]] = {}
    for record in past:
        for state in record["states"]:
            by_fact.setdefault(state["atom"], []).append(state)
    running_past = {
        f"promotion.{promotion}.{name}"
        for record in past
        for promotion, offer in offers_stated(record).items()
        if offer["runs_past_the_end"]
        for name in OFFER_FACTS
    }
    stated, turned_on = [], []
    asked: Counter = Counter()
    for row in of_split(rows, "development"):
        on_page = [
            need["atom"]
            for need in needs_of(row)
            if any(fits(state, need) for state in by_fact.get(need["atom"], []))
        ]
        if on_page:
            stated.append(row)
        offer_facts = sorted({atom for atom in on_page if atom in running_past})
        if offer_facts:
            turned_on.append(row)
            asked.update(atom.rsplit(".", 1)[1] for atom in offer_facts)
    return {
        "development": {
            "such_a_page_states_a_fact_it_needs": counted(stated),
            "and_the_fact_is_the_length_the_start_or_the_end": counted(turned_on)
            | {
                "questions_by_fact": {name: asked[name] for name in OFFER_FACTS},
                "ids": sorted(row["id"] for row in turned_on),
            },
        },
        "held_out": NOT_READ.format(what="needed facts"),
    }


def read_pages(kb: Path, records: list[dict]) -> dict[str, str]:
    """Each page's text as the search reads it, after checking that the file is the one
    the manifest was written with."""
    texts, changed = {}, []
    for record in records:
        path = kb / record["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            changed.append(record["path"])
            continue
        texts[record["path"]] = read_document(path)
    if changed:
        raise SystemExit(
            f"{len(changed)} pages under {kb} are not the files the manifest was written "
            f"with, the first of them {changed[0]}. Build the knowledge base again."
        )
    return texts


def built_from(manifest: Path, what: Path, facts_dir: Path) -> None:
    """Stop unless the facts given are the ones this was built from."""
    made = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    if made.get("facts_sha256") != facts_hash(facts_dir):
        raise SystemExit(
            f"{facts_dir} is not the facts folder {what} was built from (by {manifest}), "
            "so the counts would set it beside other facts than its own."
        )


# Questions to leave out


def left_out(rows: list[dict], areas: list[Facts], by_key_id_alone: bool = False) -> dict:
    """The questions whose answer key or label is known to be wrong, each with the rule
    that picks it, and which rules were applied to which split.

    A held-out question is picked only by the rules that take nothing but its answer
    key's id. With `by_key_id_alone` a development question is picked by those alone
    too. `picked_by` holds the id of every question picked, held-out ones among them,
    each with its split and the rule, and `held_out` the id of every held-out question,
    picked or not, so both are for telling rows apart and not for writing down.
    """
    pick = {
        "phone_totals": lambda: on_phone_totals(rows),
        "trips_cheaper_by_the_cheapest_way": lambda: cheaper_trips(rows, areas),
        "unlisted_countries_asking_a_price": lambda: asking_a_price(
            rows, policy_held(UNLISTED, areas, [])
        ),
        "out_of_scope_listed_by_hand": lambda: listed_out_of_scope(rows),
    }
    applied = {
        split: [
            name
            for name in LEAVE_OUT
            if name in BY_KEY_ID_ALONE or (split == "development" and not by_key_id_alone)
        ]
        for split in SPLITS
    }
    # A rule no split is picked by is not asked: it may take what the file does not hold.
    wanted = {name for names in applied.values() for name in names}
    picked = {name: pick[name]() for name in LEAVE_OUT if name in wanted}
    picked_by: dict[str, tuple[str, str]] = {}
    counts: dict[str, dict[str, int]] = {}
    for split, names in applied.items():
        counts[split] = {}
        for name in names:
            found = of_split(picked[name], split)
            counts[split][name] = len(found)
            picked_by |= {row["id"]: (split, name) for row in found}
    if len(picked_by) != sum(count for split in counts.values() for count in split.values()):
        raise SystemExit(
            "A question was picked by two of the rules for leaving questions out, or two "
            "rows of the question file have one id, so the counts by rule would not add up."
        )
    return {
        "rules": {name: LEAVE_OUT[name] for name in picked},
        "rules_applied": applied,
        "picked": counts,
        "picked_by": picked_by,
        "held_out": {row["id"] for row in rows if row["split"] == "held_out"},
    }


def to_leave_out(questions: Path, facts_dir: Path, by_key_id_alone: bool = False) -> dict:
    """The questions of a file to leave out, worked out from it and the facts as they are
    now, with the hashes of both. The facts have to be the ones the file was built from."""
    built_from(questions.with_name("manifest.json"), questions, facts_dir)
    found = left_out(read_questions(questions), load_all(facts_dir), by_key_id_alone)
    made_from = {"facts": facts_hash(facts_dir), "questions": file_hash(questions)}
    return found | {"made_from": made_from}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument(
        "--questions",
        type=data_path,
        nargs="+",
        help="question files, each counted by itself (default: the generation and retrieval sets)",
    )
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    files = args.questions or [data_path(name) for name in QUESTION_FILES]
    if len({file.name for file in files}) != len(files):
        raise SystemExit("Two of the question files have one name, and are told apart by it.")
    at = commit()
    if args.out:
        if args.out.exists():
            raise SystemExit(f"{args.out} is already there, and is not written over.")
        if not at or at.endswith("-changed"):
            raise SystemExit(
                "This code is not at a commit with nothing changed, so the counts could not "
                "be worked out again."
            )
    built_from(args.kb / "manifest.json", args.kb, args.facts)
    for file in files:
        built_from(file.with_name("manifest.json"), file, args.facts)
    areas = load_all(args.facts)
    manifest = args.kb / "manifest.jsonl"
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    texts = read_pages(args.kb, records)
    asked = {file.name: read_questions(file) for file in files}

    def for_each_file(count) -> dict:
        return {name: count(rows) for name, rows in asked.items()}

    unlisted = policy_held(UNLISTED, areas, records)
    dates = dates_shown(records, texts)
    cells = in_cells(records, dates)
    offers, past = offer_pages(records, texts)
    inputs = {name: file_hash(path) for name, path in kb_inputs(args.kb).items()}
    result = {
        "read_with": list(READ_WITH),
        "made_from": {
            "facts": facts_hash(args.facts),
            **inputs,
            "questions": {file.name: file_hash(file) for file in files},
        },
        "counted_at_commit": at,
        "worked_out_with": {
            "python": platform.python_version(),
            "pdfplumber": importlib.metadata.version("pdfplumber"),
        },
        "phone_totals": {
            "rule": RULES["phone_totals"],
            "pages": phone_total_pages(records, texts),
            "questions": for_each_file(lambda rows: phone_total_questions(rows, areas)),
        },
        "trips": {
            "rule": RULES["trips"],
            "questions": for_each_file(lambda rows: trip_questions(rows, areas)),
        },
        "unlisted_countries": {
            "rule": RULES["unlisted_countries"],
            "policy": unlisted,
            "wordings_that_ask_a_price_it_gives": PRICED_BY_POLICY,
            "questions": for_each_file(lambda rows: unlisted_country_questions(rows, unlisted)),
        },
        "out_of_scope": {
            "rule": RULES["out_of_scope"],
            "questions": for_each_file(lambda rows: out_of_scope_questions(rows, areas, records)),
        },
        "undated_current_pages": {
            "rule": RULES["undated_current_pages"],
            "pages": undated_pages(records, dates, cells),
            "questions": for_each_file(lambda rows: undated_page_questions(rows, cells)),
        },
        "offer_end_dates": {
            "rule": RULES["offer_end_dates"],
            "pages": offers,
            "questions": for_each_file(lambda rows: offer_questions(rows, past)),
        },
    }
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
