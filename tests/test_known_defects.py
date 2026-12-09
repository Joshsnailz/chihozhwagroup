"""How far each known defect of the built data reaches, counted from small made-up data."""

import datetime as dt
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from chihozhwagroup.baseline import summarise
from chihozhwagroup.facts import load_all
from chihozhwagroup.mockdata import facts_hash
from chihozhwagroup.questions import UNKNOWN

SCRIPTS = Path(__file__).parent.parent / "scripts"
# Wording that must never reach the output: it stands for what a held-out question asks.
HELD_OUT_WORDING = "held-out wording nobody is to see"
PLAN = "monthly_price_pence: 900, data_gb: 5, contract_months: 12, network: 4G"
FACTS = f"""
area: mobile
as_of: 2026-12-01
currency: GBP
roaming_zones:
  - {{id: zone-b, name: Zone B, countries: [Canada], daily_rate_pence: 500, fair_use_data_gb: 15}}
  - {{id: zone-c, name: Zone C, countries: [India], daily_rate_pence: 700, fair_use_data_gb: 5}}
plans:
  - {{id: lite, name: Lite, {PLAN}, included_roaming_zones: [], open_to_new_customers: true}}
  - {{id: flex, name: Flex, {PLAN}, included_roaming_zones: [], open_to_new_customers: true}}
  - {{id: bare, name: Bare, {PLAN}, included_roaming_zones: [], open_to_new_customers: true}}
  - {{id: world, name: World, {PLAN}, included_roaming_zones: [zone-b], open_to_new_customers: true}}
add_ons:
  - {{id: week-b, name: Week B, price_pence: 2500, billing: one_off, roaming_zone: zone-b, valid_days: 7, eligible_plans: [lite]}}
  - {{id: month-b, name: Month B, price_pence: 6000, billing: one_off, roaming_zone: zone-b, valid_days: 30, eligible_plans: [lite, flex]}}
  - {{id: week-c, name: Week C, price_pence: 4900, billing: one_off, roaming_zone: zone-c, valid_days: 7, eligible_plans: [lite]}}
  - {{id: always-c, name: Always C, price_pence: 100, billing: monthly, roaming_zone: zone-c, eligible_plans: [lite]}}
  - {{id: boost, name: Boost, price_pence: 100, billing: one_off, data_gb: 5, valid_days: 30, eligible_plans: [bare]}}
devices:
  - {{id: k1, name: K1, brand: Kestrel, upfront_price_pence: 14400, monthly_instalment_pence: 600, instalment_months: 24, network: 4G, storage_gb: 64, esim_supported: false, warranty_months: 12, in_stock: true}}
policies:
  - id: unlisted-countries
    name: Countries not listed
    statement: A country in none of the groups is charged at one rate.
    actioned_by: automatic
    parameters: {{pence_per_minute: 150, pence_per_text: 40}}
  - id: annual-price-rise
    name: Annual price rise
    statement: Every monthly price rises in April.
    actioned_by: automatic
    parameters: {{month: April, increase_pence: 150}}
"""


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def counts():
    return script("known_defect_counts")


@pytest.fixture
def facts_dir(tmp_path):
    folder = tmp_path / "facts"
    folder.mkdir()
    (folder / "mobile.yaml").write_text(FACTS, encoding="utf-8")
    return folder


def need(atom: str, value, item: str | None = None, announced: bool = False) -> dict:
    return {"atom": atom, "value": value, "item": item, "announced": announced}


def question(number: int, key: str, **changes) -> dict:
    """A row as the question file holds it. A held-out row is given wording to keep out."""
    row = {
        "id": f"k-{number}",
        "text": f"hi, question {number}",
        "plain": f"Question {number}?",
        "type": "compute",
        "style": "casual",
        "split": "development",
        "expected": "answer",
        "answer": 0,
        "answer_text": "£0.00",
        "needs": [],
        "traps": [],
        "entities": [],
        "key": key,
        "subsets": [],
    } | changes
    if row["split"] == "held_out":
        row |= {"text": HELD_OUT_WORDING, "answer_text": HELD_OUT_WORDING}
    return row


def asked(counts, folder: Path, rows: list[dict], name: str = "generation.jsonl") -> list[dict]:
    """The rows written as a question file and read back the way the count reads them."""
    folder.mkdir(exist_ok=True)
    file = folder / name
    file.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return counts.read_questions(file)


def state(atom: str, value, part: list[str] | None = None, true_today: bool = True) -> dict:
    return {"atom": atom, "value": value, "true_today": true_today, "part": part}


def page(kb: Path, doc_id: str, text: str, status: str = "current", **record) -> dict:
    """A page written under the knowledge base, and its line of the manifest."""
    family = doc_id.split("/")[0]
    path = kb / "docs" / f"{doc_id}.{record.pop('ext', 'md')}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return {
        "doc_id": doc_id,
        "path": str(path.relative_to(kb)),
        "family": family,
        "status": status,
        "shows_date": None,
        "states": [],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    } | record


def texts_of(counts, kb: Path, records: list[dict]) -> dict[str, str]:
    return counts.read_pages(kb, records)


# Reading the question file


def test_a_held_out_row_is_cut_down_as_it_is_read(counts, tmp_path):
    rows = asked(
        counts,
        tmp_path,
        [
            question(1, "trip:Canada:lite:3", needs=[need("plan.lite.network", "4G")], answer=1500),
            question(2, "trip:Canada:lite:5", split="held_out", needs=[need("a.b.c", 1)]),
        ],
    )
    assert set(rows[0]) == {
        *("id", "split", "key", "type", "expected", "subsets", "plain", "answer", "needs")
    }
    assert set(rows[1]) == {"id", "split", "key", "type", "expected", "subsets"}
    assert HELD_OUT_WORDING not in json.dumps(rows)


def test_a_row_with_no_subsets_is_in_none(counts):
    rows = [{"key": "a", "subsets": ["gold", "gold_blind"]}, {"key": "a", "subsets": ["gold"]}]
    rows += [{"key": "b"}]
    assert counts.counted(rows) == {"questions": 3, "answer_keys": 2, "gold": 2, "gold_blind": 1}


# 1. Phone totals


def test_phone_total_questions_are_counted_by_their_key(counts, tmp_path, facts_dir):
    rows = asked(
        counts,
        tmp_path / "questions",
        [
            # The upfront price and every instalment, added: twice what the phone costs.
            question(1, "device-total:k1", answer=28800, subsets=["gold", "gold_blind"]),
            question(2, "device-total:k1", answer=28800, subsets=["gold"]),
            # On such a key, and its value is the price once: counted by key, and not as the sum.
            question(3, "device-total:k1", answer=14400),
            # A phone the facts do not hold cannot be checked.
            question(4, "device-total:k9", answer=28800),
            question(5, "device-total:k1", split="held_out", answer=28800),
            # Another kind of sum over the same phone.
            question(6, "bundle:k1:lite", answer=1500),
        ],
    )
    found = counts.phone_total_questions(rows, load_all(facts_dir))
    assert found["development"] == {
        "questions": 4,
        "answer_keys": 2,
        "gold": 2,
        "gold_blind": 1,
        "ids": ["k-1", "k-2", "k-3", "k-4"],
        "key_is_the_upfront_price_plus_the_instalments": 2,
    }
    held_out = found["held_out"]
    assert (held_out["questions"], held_out["answer_keys"]) == (1, 1)
    assert "ids" not in held_out
    assert held_out["key_is_the_upfront_price_plus_the_instalments"].startswith("not worked out")


def test_a_page_is_counted_where_it_prints_the_upfront_price_and_then_the_instalments(
    counts, tmp_path
):
    records = [
        page(
            tmp_path,
            "bundles/k1-on-lite-aaaaaa",
            "The K1 costs £144 upfront, then £6 a month for 24 months.",
            ext="txt",
        ),
        page(
            tmp_path,
            "bundles/k1-on-flex-bbbbbb",
            "<p>The K1 costs £3.50 upfront, then 50p a month for 7 months.</p>",
            status="stale",
            ext="html",
        ),
        # Both prices, each as a detail of its own, with nothing that adds them.
        page(
            tmp_path,
            "articles/device-k1-cccccc",
            "- **Upfront price:** £144\n- **Monthly instalment:** £6\n- **Instalment:** 24 months",
        ),
        # A plan's price, said the same way.
        page(tmp_path, "offers/x-dddddd", "Lite costs £9 a month for 12 months."),
    ]
    found = counts.phone_total_pages(records, texts_of(counts, tmp_path, records))
    assert found == {
        "printing_both_prices": 2,
        "by_status": {"current": 1, "stale": 1},
        "by_family": {"bundles": 2},
    }


# 2. Trips


@pytest.mark.parametrize(
    ("days", "passes", "least", "by_whole_periods"),
    [
        # A week at £25 against £5 a day.
        (3, [(2500, 7)], 1500, 1500),
        (5, [(2500, 7)], 2500, 2500),
        (6, [(2500, 7)], 2500, 3000),
        (7, [(2500, 7)], 2500, 2500),
        (10, [(2500, 7)], 4000, 4000),
        (14, [(2500, 7)], 5000, 5000),
        # A month at £60 is cheaper than 14 days at £5, and no whole month fits in them.
        (14, [(6000, 30)], 6000, 7000),
        (14, [(2500, 7), (6000, 30)], 5000, 5000),
        # 13 days: a week and six days, or two weeks with a day not used.
        (13, [(2500, 7)], 5000, 5500),
        # An add-on dearer than the days it covers is never the cheaper way.
        (14, [(4000, 7)], 7000, 7000),
        (14, [], 7000, 7000),
    ],
)
def test_the_least_a_trip_costs_by_each_rule(counts, days, passes, least, by_whole_periods):
    assert counts.cheapest(days, 500, passes) == least
    assert counts.whole_periods(days, 500, passes) == by_whole_periods


def test_a_trip_is_counted_where_an_add_on_makes_it_cost_less_than_its_key(
    counts, tmp_path, facts_dir
):
    rows = asked(
        counts,
        tmp_path / "questions",
        [
            # Three days at the daily rate cost less than a week.
            question(1, "trip:Canada:lite:3", answer=1500),
            # Five days cost what the week does: the same is not cheaper.
            question(2, "trip:Canada:lite:5", answer=2500),
            # A week and three days: £40 against a key of £50, by either rule.
            question(3, "trip:Canada:lite:10", answer=5000, subsets=["gold", "gold_blind"]),
            # Flex can take the month alone: £60 against £70, and no whole month fits.
            question(4, "trip:Canada:flex:14", answer=7000, subsets=["gold"]),
            # The plan includes the zone, so the key is nothing and nothing is cheaper.
            question(5, "trip:Canada:world:14", answer=0),
            # No roaming add-on for this plan: its data add-on is no way to roam.
            question(6, "trip:Canada:bare:14", answer=7000),
            # The week in this zone costs what seven days do, and the zone's other add-on
            # does not say how many days it lasts.
            question(7, "trip:India:lite:7", answer=4900),
            # The key's value is not the daily total: said, and still counted by its key.
            question(8, "trip:Canada:lite:14", answer=5000),
            question(9, "trip:Canada:lite:14", split="held_out"),
            question(10, "trip:Canada:world:7", split="held_out"),
            question(11, "call:Canada:lite:10", answer=100),
        ],
    )
    found = counts.trip_questions(rows, load_all(facts_dir))
    assert found["with_a_trip_key"]["development"] == {
        "questions": 8,
        "answer_keys": 8,
        "gold": 2,
        "gold_blind": 1,
        "key_is_the_daily_total_worked_out_here": 7,
    }
    assert found["with_a_trip_key"]["held_out"]["questions"] == 2
    in_the_plan = found["roaming_is_in_the_plan"]
    assert (in_the_plan["development"]["questions"], in_the_plan["held_out"]["questions"]) == (1, 1)
    cheaper = found["cheaper_by_the_cheapest_way"]
    assert cheaper["development"]["ids"] == ["k-3", "k-4", "k-8"]
    assert (cheaper["development"]["gold"], cheaper["development"]["gold_blind"]) == (2, 1)
    assert cheaper["development"]["answer_keys_listed"] == [
        {
            "answer_key": "trip:Canada:flex:14",
            "key_pence": 7000,
            "cheapest_pence": 6000,
            "whole_periods_pence": 7000,
        },
        {
            "answer_key": "trip:Canada:lite:14",
            "key_pence": 7000,
            "cheapest_pence": 5000,
            "whole_periods_pence": 5000,
        },
    ]
    # The key of a blind-labelled question is counted and not listed: its cost is the
    # question's answer.
    assert cheaper["development"]["answer_keys_of_blind_labelled_questions_not_listed"] == 1
    assert found["with_a_trip_key"]["held_out"][
        "key_is_the_daily_total_worked_out_here"
    ].startswith("not worked out")
    # Counted from the key's id alone, and neither its id nor its key is listed.
    assert cheaper["held_out"] == {"questions": 1, "answer_keys": 1, "gold": 0, "gold_blind": 0}
    assert found["cheaper_by_whole_periods"]["development"]["ids"] == ["k-3", "k-8"]
    assert found["cheaper_by_whole_periods"]["held_out"]["questions"] == 1


@pytest.mark.parametrize("key", ["trip:Peru:lite:7", "trip:Canada:max:7", "trip:Canada:lite:week"])
def test_a_trip_key_the_facts_cannot_place_stops_the_count(counts, tmp_path, facts_dir, key):
    rows = asked(counts, tmp_path / "questions", [question(1, key)])
    with pytest.raises(SystemExit, match="is not a country in a roaming zone, a plan"):
        counts.trip_questions(rows, load_all(facts_dir))


# 3. Calls to a country the facts do not list


CALL = "How much a minute is a call to {n}?"
ROAM = "How much a day is roaming in {n}?"


def decline(number: int, key: str, plain: str, **changes) -> dict:
    kind = {"type": "unknown_product", "expected": "decline", "answer": None}
    return question(number, key, plain=plain, **(kind | changes))


def test_the_wordings_that_ask_a_price_are_the_generator_s(counts):
    assert set(counts.PRICED_BY_POLICY) <= set(UNKNOWN["country"][1])
    assert {CALL, ROAM} <= set(UNKNOWN["country"][1])


def test_an_unknown_country_is_counted_where_the_question_asks_a_price_the_policy_gives(
    counts, tmp_path, facts_dir
):
    rows = asked(
        counts,
        tmp_path / "questions",
        [
            decline(1, "unknown-country:Peru", CALL.format(n="Peru"), subsets=["gold"]),
            # The styled wording is another sentence: the wording before styling is what counts.
            decline(2, "unknown-country:Fiji", CALL.format(n="Fiji"), text="hey, call to fiji"),
            # The policy gives no price for roaming there.
            decline(3, "unknown-country:Peru", ROAM.format(n="Peru")),
            # The generator's wording with another country's name is not this key's question.
            decline(4, "unknown-country:Peru", CALL.format(n="Fiji")),
            decline(5, "unknown-country:Peru", "What does it cost to ring Peru?"),
            # A product the facts do not hold, asked about in the same words.
            decline(6, "unknown-phone:Peru", CALL.format(n="Peru")),
            decline(7, "unknown-country:Peru", CALL.format(n="Peru"), split="held_out"),
            decline(8, "unknown-country:Chile", ROAM.format(n="Chile"), split="held_out"),
        ],
    )
    policy = counts.policy_held("unlisted-countries", load_all(facts_dir), [])
    found = counts.unlisted_country_questions(rows, policy)
    assert found["with_an_unknown_country_key"]["development"] == {
        "questions": 5,
        "answer_keys": 2,
        "gold": 1,
        "gold_blind": 0,
        "by_wording": {CALL: 2, ROAM: 1, "another wording": 2},
    }
    assert found["asks_a_price_the_policy_gives"]["development"] == {
        "questions": 2,
        "answer_keys": 2,
        "gold": 1,
        "gold_blind": 0,
        "ids": ["k-1", "k-2"],
    }
    # Two held-out questions have such a key. What they ask is not looked at.
    held_out = found["with_an_unknown_country_key"]["held_out"]
    assert (held_out["questions"], held_out["answer_keys"]) == (2, 2)
    assert held_out["by_wording"].startswith("not worked out")
    assert found["asks_a_price_the_policy_gives"]["held_out"].startswith("not worked out")


def test_no_question_asks_a_price_the_policy_gives_where_the_facts_hold_no_such_price(
    counts, tmp_path
):
    rows = asked(counts, tmp_path, [decline(1, "unknown-country:Peru", CALL.format(n="Peru"))])
    for policy in (
        {"id": "unlisted-countries", "in_the_facts": False},
        {"id": "unlisted-countries", "in_the_facts": True, "parameters": {"pence_per_text": 40}},
    ):
        found = counts.unlisted_country_questions(rows, policy)
        assert found["asks_a_price_the_policy_gives"]["development"]["questions"] == 0
        assert found["with_an_unknown_country_key"]["development"]["questions"] == 1


def test_a_wording_the_generator_no_longer_has_stops_the_count(counts, monkeypatch):
    monkeypatch.setattr(counts, "PRICED_BY_POLICY", {"What is a call to {n}?": "pence_per_minute"})
    with pytest.raises(SystemExit, match="no longer has the wording"):
        counts.unlisted_country_questions([], {"parameters": {"pence_per_minute": 150}})


def test_what_the_facts_hold_of_a_policy_and_the_current_pages_that_state_it(counts, facts_dir):
    atom = "policy.unlisted-countries.pence_per_minute"
    records = [
        {"status": "current", "states": [state(atom, 150)]},
        {
            "status": "current",
            "states": [state(atom, 150), state(atom.replace("minute", "text"), 40)],
        },
        # An out-of-date copy, and a current page that gives an earlier value.
        {"status": "stale", "states": [state(atom, 150)]},
        {"status": "current", "states": [state(atom, 120, true_today=False)]},
    ]
    areas = load_all(facts_dir)
    assert counts.policy_held("unlisted-countries", areas, records) == {
        "id": "unlisted-countries",
        "in_the_facts": True,
        "name": "Countries not listed",
        "parameters": {"pence_per_minute": 150, "pence_per_text": 40},
        "current_pages_stating_each": {"pence_per_minute": 2, "pence_per_text": 1},
    }
    assert counts.policy_held("no-such-policy", areas, records) == {
        "id": "no-such-policy",
        "in_the_facts": False,
    }


# 4. The out-of-scope question a policy answers


def test_the_out_of_scope_question_is_listed_and_marked_as_not_found_by_a_rule(
    counts, tmp_path, facts_dir
):
    listed = counts.LISTED_OUT_OF_SCOPE[0]["id"]
    scope = {"type": "out_of_scope", "expected": "decline", "answer": None}
    rows = asked(
        counts,
        tmp_path / "questions",
        [
            question(1, "out-of-scope:Will prices go up?", **scope) | {"id": listed},
            # The same question in another style has another id and the same answer key.
            question(2, "out-of-scope:Will prices go up?", subsets=["gold"], **scope),
            question(3, "out-of-scope:Which laptop is best?", **scope),
            question(4, f"out-of-scope:{HELD_OUT_WORDING}", split="held_out", **scope),
            question(5, "unknown-country:Peru", **scope),
        ],
    )
    atom = "policy.annual-price-rise.increase_pence"
    records = [{"status": "current", "states": [state(atom, 150)]}]
    found = counts.out_of_scope_questions(rows, load_all(facts_dir), records)
    development = found["with_an_out_of_scope_key"]["development"]
    assert (development["questions"], development["answer_keys"], development["gold"]) == (3, 2, 1)
    assert found["with_an_out_of_scope_key"]["held_out"]["questions"] == 1
    assert found["listed"] == [
        {
            "id": listed,
            "listed_by_hand_not_found_by_a_rule": True,
            "in_this_file": True,
            "split": "development",
            "type": "out_of_scope",
            "expected": "decline",
            "subsets": [],
            "questions_with_its_answer_key": {"development": 2, "held_out": 0},
            "answered_by_policy": {
                "id": "annual-price-rise",
                "in_the_facts": True,
                "name": "Annual price rise",
                "parameters": {"month": "April", "increase_pence": 150},
                "current_pages_stating_each": {"month": 0, "increase_pence": 1},
            },
        }
    ]
    # The key of an out-of-scope question holds its wording, and no key is put out.
    assert HELD_OUT_WORDING not in json.dumps(found)
    assert "Will prices go up?" not in json.dumps(found)

    elsewhere = counts.out_of_scope_questions(rows[1:], load_all(facts_dir), records)
    assert elsewhere["listed"][0]["in_this_file"] is False
    assert "split" not in elsewhere["listed"][0]
    assert elsewhere["listed"][0]["answered_by_policy"]["in_the_facts"] is True


# 5. Current pages with no date


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("# Lite\n\n_Last updated 3 November 2026_\n\nLite costs £9.", dt.date(2026, 11, 3)),
        ("LITE\n\nLast updated 14 October 2026\n\nLite costs £9.", dt.date(2026, 10, 14)),
        ("Lite Last updated 1 December 2026 Lite costs £9.", dt.date(2026, 12, 1)),
        (
            "# Lite changes\n\n_Published 1 March 2026_\n\nFrom 1 April 2026 it is £9.",
            dt.date(2026, 3, 1),
        ),
        # A date in the body is not the page's own.
        ("# Offer\n\n- **Starts on:** 1 March 2026\n- **Ends on:** 28 February 2027", None),
        ("From 1 April 2026, the price of Lite changes from £7.50 to £9.", None),
        ("Lite costs £9.", None),
        # Not a day, a month's name and a year.
        ("Last updated recently.", None),
        ("Last updated 3 Brumaire 2026", None),
        ("Last updated November 2026", None),
        ("Unpublished 1 March 2026", None),
    ],
)
def test_the_date_a_page_shows_as_its_own(counts, text, shown):
    assert counts.date_shown(text) == shown


def test_an_html_page_s_date_is_read_as_the_search_reads_it(counts, tmp_path):
    html = '<main><h1>Lite</h1>\n<p class="updated">Last updated 3 November 2026</p>\n</main>'
    records = [page(tmp_path, "articles/plan-lite-aaaaaa", html, ext="html")]
    texts = texts_of(counts, tmp_path, records)
    assert counts.dates_shown(records, texts) == {
        "docs/articles/plan-lite-aaaaaa.html": dt.date(2026, 11, 3)
    }


DATED = "_Last updated 3 November 2026_\n\n"
OLDER = "_Last updated 20 March 2026_\n\n"
PRICE = "plan.lite.monthly_price_pence"
DATA = "plan.lite.data_gb"
ZONES = "plan.lite.included_roaming_zones"


def pages_in_every_cell(kb: Path) -> list[dict]:
    """Pages for each of the four cells, and pages that belong in none."""
    now = [state(PRICE, 900), state(DATA, 5)]
    then = [state(PRICE, 750, true_today=False), state(DATA, 5)]
    return [
        # The out-of-date copy is dated and the current one is not.
        page(kb, "towns/a-aaaaaa", "Lite costs £9.", states=now),
        page(
            kb,
            "towns/a-bbbbbb",
            OLDER + "Lite costs £7.50.",
            "stale",
            states=then,
            shows_date="2026-03-20",
        ),
        # Both are dated. Of two out-of-date copies one dated is enough.
        page(kb, "towns/b-aaaaaa", DATED + "Lite costs £9.", states=now, shows_date="2026-11-03"),
        page(
            kb,
            "towns/b-bbbbbb",
            OLDER + "Lite costs £7.50.",
            "stale",
            states=then,
            shows_date="2026-03-20",
        ),
        page(
            kb,
            "towns/b-cccccc",
            "Lite costs £6.",
            "stale",
            states=[state(PRICE, 600, true_today=False)],
        ),
        # Only the current copy is dated.
        page(kb, "faqs/c-aaaaaa", DATED + "Lite costs £9.", states=now, shows_date="2026-11-03"),
        page(kb, "faqs/c-bbbbbb", "Lite costs £7.50.", "stale", states=then),
        # Neither is dated. The offer's start is not the page's date.
        page(
            kb,
            "offers/d-aaaaaa",
            "Lite costs £9. Starts on: 1 March 2026.",
            states=[state(DATA, 5)],
        ),
        page(
            kb,
            "offers/d-bbbbbb",
            "Lite costs £7.50. Starts on: 1 March 2026.",
            "stale",
            states=[state(DATA, 5)],
        ),
        # A page with no out-of-date copy, and an out-of-date page with no current copy.
        page(kb, "faqs/e-aaaaaa", "Lite has 5 GB.", states=now),
        page(kb, "bundles/f-aaaaaa", OLDER + "No longer sold.", "stale", shows_date="2026-03-20"),
    ]


def test_pages_are_counted_by_which_of_their_copies_show_a_date(counts, tmp_path):
    records = pages_in_every_cell(tmp_path)
    dates = counts.dates_shown(records, texts_of(counts, tmp_path, records))
    found = counts.undated_pages(records, dates, counts.in_cells(records, dates))
    assert found == {
        "with_a_current_and_an_out_of_date_copy": 4,
        "out_of_date_copies_of_them": 5,
        "by_date_shown": {
            "out_of_date_copy_dated_and_current_copy_not": 1,
            "both_dated": 1,
            "current_copy_dated_and_out_of_date_copy_not": 1,
            "neither_dated": 1,
        },
        "both_dated_and_an_out_of_date_copy_shows_no_earlier_date": 0,
        "by_family": {
            "faqs": {
                "out_of_date_copy_dated_and_current_copy_not": 0,
                "both_dated": 0,
                "current_copy_dated_and_out_of_date_copy_not": 1,
                "neither_dated": 0,
            },
            "offers": {
                "out_of_date_copy_dated_and_current_copy_not": 0,
                "both_dated": 0,
                "current_copy_dated_and_out_of_date_copy_not": 0,
                "neither_dated": 1,
            },
            "towns": {
                "out_of_date_copy_dated_and_current_copy_not": 1,
                "both_dated": 1,
                "current_copy_dated_and_out_of_date_copy_not": 0,
                "neither_dated": 0,
            },
        },
        "with_a_current_copy_alone": 1,
        "with_out_of_date_copies_alone": 1,
        "copies_whose_date_is_not_the_one_in_the_manifest": 0,
    }


def test_a_date_that_differs_from_the_manifest_s_and_a_later_out_of_date_copy_are_counted(
    counts, tmp_path
):
    records = [
        page(tmp_path, "towns/a-aaaaaa", OLDER + "Lite costs £9.", shows_date="2026-03-20"),
        # The out-of-date copy shows the later date of the two.
        page(
            tmp_path,
            "towns/a-bbbbbb",
            DATED + "Lite costs £7.50.",
            "stale",
            shows_date="2026-11-03",
        ),
        # The same date on both tells a reader no more than a later one would.
        page(tmp_path, "towns/e-aaaaaa", DATED + "Lite costs £9.", shows_date="2026-11-03"),
        page(
            tmp_path, "towns/e-bbbbbb", DATED + "Lite costs £8.", "stale", shows_date="2026-11-03"
        ),
        # The current copy has the later date, as it should.
        page(tmp_path, "towns/f-aaaaaa", DATED + "Lite costs £9.", shows_date="2026-11-03"),
        page(
            tmp_path, "towns/f-bbbbbb", OLDER + "Lite costs £8.", "stale", shows_date="2026-03-20"
        ),
        # The manifest says this page shows a date, and it shows none; and the other way.
        page(tmp_path, "faqs/b-aaaaaa", "Lite has 5 GB.", shows_date="2026-11-03"),
        page(tmp_path, "faqs/c-aaaaaa", DATED + "Lite is 4G."),
        page(tmp_path, "faqs/d-aaaaaa", DATED + "Lite is 4G.", shows_date="2026-11-04"),
    ]
    dates = counts.dates_shown(records, texts_of(counts, tmp_path, records))
    found = counts.undated_pages(records, dates, counts.in_cells(records, dates))
    assert found["by_date_shown"]["both_dated"] == 3
    assert found["both_dated_and_an_out_of_date_copy_shows_no_earlier_date"] == 2
    assert found["copies_whose_date_is_not_the_one_in_the_manifest"] == 3


def test_a_page_with_two_current_copies_or_a_name_that_is_no_copy_s_stops_the_count(
    counts, tmp_path
):
    twice = [page(tmp_path, "towns/a-aaaaaa", "x"), page(tmp_path, "towns/a-bbbbbb", "y")]
    with pytest.raises(SystemExit, match="towns/a has 2 current copies"):
        counts.in_cells(twice, {record["path"]: None for record in twice})
    with pytest.raises(SystemExit, match="not a page's name and six characters"):
        counts.copies([page(tmp_path, "towns/a-page", "x")])


def test_a_question_rests_on_a_page_whose_current_copy_states_a_fact_it_needs(counts, tmp_path):
    records = pages_in_every_cell(tmp_path)
    records += [
        # A page that covers one item of a list, in both of its copies.
        page(
            tmp_path,
            "countries/g-aaaaaa",
            "Zone B is not in Lite.",
            states=[state(ZONES, [], ["zone-b"])],
        ),
        page(
            tmp_path,
            "countries/g-bbbbbb",
            "Zone B is in Lite.",
            "stale",
            states=[state(ZONES, ["zone-b"], ["zone-b"], False)],
        ),
    ]
    dates = counts.dates_shown(records, texts_of(counts, tmp_path, records))
    rows = asked(
        counts,
        tmp_path / "questions",
        [
            # The price changed: every page that has it in both copies disagrees on it.
            question(1, "lookup:price", needs=[need(PRICE, 900)], subsets=["gold", "gold_blind"]),
            # The allowance is the same in every copy.
            question(2, "lookup:data", needs=[need(DATA, 5)], subsets=["gold"]),
            # The value needed is the earlier one, which no current copy states.
            question(3, "history:price", needs=[need(PRICE, 750)]),
            # The day of a change is given by an announcement alone.
            question(4, "history:when", needs=[need(PRICE, 900, announced=True)]),
            # One item of a list: the page covers it, and its out-of-date copy differs.
            question(5, "trip:Canada:lite:3", needs=[need(ZONES, [], "zone-b")]),
            # Another item of the list, which the page does not cover.
            question(6, "trip:India:lite:3", needs=[need(ZONES, [], "zone-c")]),
            question(7, "lookup:nothing"),
            question(8, "lookup:price", split="held_out", needs=[need(PRICE, 900)]),
        ],
    )
    found = counts.undated_page_questions(rows, counts.in_cells(records, dates))
    stated = "the_current_copy_states_a_fact_it_needs"
    another = "and_an_out_of_date_copy_gives_another_value"

    def ids(cell: str, which: str) -> tuple[int, int, int]:
        got = found["development"][cell][which]
        return got["questions"], got["gold"], got["gold_blind"]

    # Questions 1 and 2 on the price and allowance pages, question 5 on the list page.
    assert ids("out_of_date_copy_dated_and_current_copy_not", stated) == (2, 2, 1)
    assert ids("out_of_date_copy_dated_and_current_copy_not", another) == (1, 1, 1)
    assert ids("both_dated", stated) == (2, 2, 1)
    assert ids("both_dated", another) == (1, 1, 1)
    assert ids("current_copy_dated_and_out_of_date_copy_not", another) == (1, 1, 1)
    # The undated pair states the allowance alone, and the list page is undated too.
    assert ids("neither_dated", stated) == (2, 1, 0)
    assert ids("neither_dated", another) == (1, 0, 0)
    # A question in several cells is one question.
    assert ids("any_of_the_four", stated) == (3, 2, 1)
    assert ids("any_of_the_four", another) == (2, 1, 1)
    # The narrow count names its questions, so that a result can be given without them.
    narrow = found["development"]["any_of_the_four"][another]["ids"]
    assert len(narrow) == 2 and narrow == sorted(narrow)
    assert all("ids" not in found["development"][cell][stated] for cell in found["development"])
    assert found["held_out"].startswith("not worked out")


# 6. Offer end dates


@pytest.mark.parametrize(
    ("day", "months", "later"),
    [
        (dt.date(2026, 3, 1), 24, dt.date(2028, 3, 1)),
        (dt.date(2026, 10, 1), 3, dt.date(2027, 1, 1)),
        (dt.date(2026, 11, 20), 6, dt.date(2027, 5, 20)),
        # The month has no such day.
        (dt.date(2026, 8, 31), 6, dt.date(2027, 2, 28)),
        (dt.date(2027, 8, 31), 6, dt.date(2028, 2, 29)),
        (dt.date(2026, 12, 15), 1, dt.date(2027, 1, 15)),
    ],
)
def test_the_same_day_some_months_on(counts, day, months, later):
    assert counts.months_on(day, months) == later


def offer(promotion: str, months: int, starts: str, ends: str, *others: dict) -> list[dict]:
    stem = f"promotion.{promotion}"
    return [
        state(f"{stem}.discount_months", months),
        state(f"{stem}.starts_on", starts),
        state(f"{stem}.ends_on", ends),
        *others,
    ]


def offer_pages(kb: Path) -> list[dict]:
    saver = offer("saver", 24, "2026-03-01", "2027-02-28", state(PRICE, 900))
    year = offer("year", 12, "2026-03-01", "2027-02-28")
    return [
        # Two years of discount, and an end date a year after the start.
        page(
            kb,
            "offers/saver-lite-aaaaaa",
            "Save £4 a month for 24 months.\n- **Starts on:** 1 March 2026\n- **Ends on:** 28 February 2027",
            states=saver,
        ),
        page(
            kb,
            "offers/saver-lite-bbbbbb",
            "Save £4 a month for 24 months. Starts on 1 March 2026. Ends on 28 February 2027.",
            "stale",
            states=saver,
        ),
        page(
            kb,
            "articles/promotion-saver-aaaaaa",
            "- **Discount:** 24 months\n- **Starts on:** 1 March 2026\n- **Ends on:** 28 February 2027",
            states=saver,
        ),
        # A year of discount that ends on the end date itself.
        page(
            kb,
            "offers/year-lite-aaaaaa",
            "Save £2 a month for 12 months. Starts on 1 March 2026. Ends on 28 February 2027.",
            states=year,
        ),
        # Shorter than the time it can be taken up in.
        page(
            kb,
            "offers/short-lite-aaaaaa",
            "Save £5 a month for 2 months. Starts on 1 January 2026. Ends on 31 December 2026.",
            states=offer("short", 2, "2026-01-01", "2026-12-31"),
        ),
        # One day too long.
        page(
            kb,
            "offers/day-lite-aaaaaa",
            "Save £5 a month for 3 months. Starts on 1 October 2026. Ends on 30 December 2026.",
            states=offer("day", 3, "2026-10-01", "2026-12-30"),
        ),
        # The length and the end with no start, and a page about a plan.
        page(
            kb,
            "faqs/saver-ends-aaaaaa",
            "24 months. Ends on 28 February 2027.",
            states=offer("saver", 24, "2026-03-01", "2027-02-28")[::2],
        ),
        page(kb, "faqs/lite-price-aaaaaa", "£9.", states=[state(PRICE, 900)]),
    ]


def test_an_offer_page_is_counted_where_the_discount_runs_past_the_end_date(counts, tmp_path):
    records = offer_pages(tmp_path)
    found, past = counts.offer_pages(records, texts_of(counts, tmp_path, records))
    assert found["stating_a_length_a_start_and_an_end"] == {
        "pages": 6,
        "by_status": {"current": 5, "stale": 1},
        "by_family": {"articles": 1, "offers": 5},
    }
    assert found["where_the_length_runs_past_the_end"] == {
        "pages": 4,
        "by_status": {"current": 3, "stale": 1},
        "by_family": {"articles": 1, "offers": 3},
    }
    assert [record["doc_id"] for record in past] == [
        *("offers/saver-lite-aaaaaa", "offers/saver-lite-bbbbbb"),
        *("articles/promotion-saver-aaaaaa", "offers/day-lite-aaaaaa"),
    ]
    assert found["not_printed_as_the_manifest_states"] == 0
    by_promotion = {entry["promotion"]: entry for entry in found["by_promotion"]}
    assert by_promotion["saver"] == {
        "promotion": "saver",
        "discount_months": 24,
        "starts_on": "2026-03-01",
        "ends_on": "2027-02-28",
        "discount_would_run_to": "2028-02-29",
        "runs_past_the_end": True,
        "pages": 3,
    }
    assert by_promotion["year"]["discount_would_run_to"] == "2027-02-28"
    assert [by_promotion[name]["runs_past_the_end"] for name in ("year", "short", "day")] == [
        *(False, False, True)
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Save £4 a month for 24 months. Starts on 1 March 2026.",
        "Save £4 a month for 24 months. Starts on 1 March 2026. Ends on 28 February 2028.",
        "Save £4 a month for 124 months. Starts on 1 March 2026. Ends on 28 February 2027.",
    ],
)
def test_a_page_that_does_not_print_what_the_manifest_says_it_states_is_counted(
    counts, tmp_path, text
):
    states = offer("saver", 24, "2026-03-01", "2027-02-28")
    records = [page(tmp_path, "offers/saver-lite-aaaaaa", text, states=states)]
    found, _ = counts.offer_pages(records, texts_of(counts, tmp_path, records))
    assert found["stating_a_length_a_start_and_an_end"]["pages"] == 1
    assert found["not_printed_as_the_manifest_states"] == 1


def test_a_question_rests_on_an_offer_page_whose_length_runs_past_the_end(counts, tmp_path):
    records = offer_pages(tmp_path)
    _, past = counts.offer_pages(records, texts_of(counts, tmp_path, records))
    rows = asked(
        counts,
        tmp_path / "questions",
        [
            question(
                1,
                "lookup:saver-length",
                needs=[need("promotion.saver.discount_months", 24)],
                subsets=["gold"],
            ),
            question(
                2,
                "lookup:saver-end",
                needs=[
                    need("promotion.saver.ends_on", "2027-02-28"),
                    need("promotion.saver.starts_on", "2026-03-01"),
                ],
            ),
            # The plan's price is on such a page, and is not what the reading turns on.
            question(
                3, "lookup:lite-price", needs=[need(PRICE, 900)], subsets=["gold", "gold_blind"]
            ),
            # An offer whose length does not run past its end.
            question(4, "lookup:year-end", needs=[need("promotion.year.ends_on", "2027-02-28")]),
            # Another value than the page states.
            question(5, "lookup:saver-length", needs=[need("promotion.saver.discount_months", 12)]),
            question(
                6,
                "lookup:saver-length",
                split="held_out",
                needs=[need("promotion.saver.discount_months", 24)],
            ),
        ],
    )
    found = counts.offer_questions(rows, past)
    assert found["development"] == {
        "such_a_page_states_a_fact_it_needs": {
            "questions": 3,
            "answer_keys": 3,
            "gold": 2,
            "gold_blind": 1,
        },
        "and_the_fact_is_the_length_the_start_or_the_end": {
            "questions": 2,
            "answer_keys": 2,
            "gold": 1,
            "gold_blind": 0,
            "questions_by_fact": {"discount_months": 1, "starts_on": 1, "ends_on": 1},
            # The ids, so that a result can be given with these questions left out.
            "ids": ["k-1", "k-2"],
        },
    }
    assert found["held_out"].startswith("not worked out")


# The whole command


@pytest.fixture
def built(tmp_path, facts_dir, monkeypatch):
    """A knowledge base and a question file built from the facts, and the command to count."""
    kb = tmp_path / "kb"
    records = [*pages_in_every_cell(kb), *offer_pages(kb)]
    records += [
        page(
            kb,
            "bundles/k1-on-lite-aaaaaa",
            "The K1 costs £144 upfront, then £6 a month for 24 months.",
        )
    ]
    (kb / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    made = {"facts_sha256": facts_hash(facts_dir)}
    (kb / "manifest.json").write_text(json.dumps(made))
    questions = tmp_path / "questions" / "generation.jsonl"
    questions.parent.mkdir()
    rows = [
        question(1, "device-total:k1", answer=28800, subsets=["gold"]),
        question(2, "trip:Canada:lite:10", answer=5000),
        decline(3, "unknown-country:Peru", CALL.format(n="Peru")),
        question(4, "lookup:price", needs=[need(PRICE, 900)]),
        question(5, "device-total:k1", split="held_out"),
        decline(6, "unknown-country:Peru", CALL.format(n="Peru"), split="held_out"),
        decline(7, f"out-of-scope:{HELD_OUT_WORDING}", HELD_OUT_WORDING, split="held_out"),
    ]
    questions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    questions.with_name("manifest.json").write_text(json.dumps(made))
    command = ["known_defect_counts.py", "--facts", str(facts_dir), "--kb", str(kb)]
    return kb, questions, [*command, "--questions", str(questions)]


def run(counts, monkeypatch, capsys, command: list[str], at: str | None = "abc") -> dict:
    monkeypatch.setattr(counts, "commit", lambda: at)
    monkeypatch.setattr(sys, "argv", command)
    counts.main()
    return json.loads(capsys.readouterr().out)


def stops(counts, monkeypatch, command: list[str], message: str, at: str | None = "abc") -> None:
    monkeypatch.setattr(counts, "commit", lambda: at)
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit, match=message):
        counts.main()


def test_the_count_is_written_with_what_it_was_made_from(
    counts, built, facts_dir, monkeypatch, capsys
):
    kb, questions, command = built
    out = questions.parent.parent / "known-defects.json"
    printed = run(counts, monkeypatch, capsys, [*command, "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8")) == printed
    assert printed["counted_at_commit"] == "abc"
    assert printed["made_from"] == {
        "facts": facts_hash(facts_dir),
        "kb": hashlib.sha256((kb / "manifest.jsonl").read_bytes()).hexdigest(),
        "kb_content": hashlib.sha256((kb / "manifest.json").read_bytes()).hexdigest(),
        "questions": {
            "generation.jsonl": hashlib.sha256(questions.read_bytes()).hexdigest(),
        },
    }
    assert set(printed["worked_out_with"]) == {"python", "pdfplumber"}
    defects = ("phone_totals", "trips", "unlisted_countries", "out_of_scope")
    defects += ("undated_current_pages", "offer_end_dates")
    assert all(printed[name]["rule"] for name in defects)
    asked_of = {name: printed[name]["questions"]["generation.jsonl"] for name in defects}
    assert asked_of["phone_totals"]["development"]["ids"] == ["k-1"]
    assert asked_of["phone_totals"]["held_out"]["questions"] == 1
    assert printed["phone_totals"]["pages"]["printing_both_prices"] == 1
    assert asked_of["trips"]["cheaper_by_the_cheapest_way"]["development"]["ids"] == ["k-2"]
    unlisted = asked_of["unlisted_countries"]
    assert unlisted["asks_a_price_the_policy_gives"]["development"]["ids"] == ["k-3"]
    assert unlisted["with_an_unknown_country_key"]["held_out"]["questions"] == 1
    assert printed["unlisted_countries"]["policy"]["parameters"]["pence_per_minute"] == 150
    assert asked_of["out_of_scope"]["listed"][0]["in_this_file"] is False
    assert asked_of["out_of_scope"]["with_an_out_of_scope_key"]["held_out"]["questions"] == 1
    assert printed["undated_current_pages"]["pages"]["with_a_current_and_an_out_of_date_copy"] == 5
    undated = asked_of["undated_current_pages"]["development"]["any_of_the_four"]
    assert undated["and_an_out_of_date_copy_gives_another_value"]["questions"] == 1
    assert printed["offer_end_dates"]["pages"]["where_the_length_runs_past_the_end"]["pages"] == 4
    offers = asked_of["offer_end_dates"]["development"]
    assert offers["such_a_page_states_a_fact_it_needs"]["questions"] == 1
    # Nothing a held-out question asks, and no held-out id, is in what is written.
    written = out.read_text(encoding="utf-8")
    assert HELD_OUT_WORDING not in written
    assert not any(f'"k-{number}"' in written for number in (5, 6, 7))


def test_an_earlier_count_is_not_written_over_and_changed_code_writes_none(
    counts, built, monkeypatch, capsys
):
    _, questions, command = built
    out = questions.parent.parent / "known-defects.json"
    for at in ("abc-changed", None):
        stops(counts, monkeypatch, [*command, "--out", str(out)], "not at a commit", at=at)
        assert not out.exists()
    # Without --out it is printed whatever the state of the code.
    assert run(counts, monkeypatch, capsys, command, at="abc-changed")["counted_at_commit"]
    out.write_text("kept")
    stops(counts, monkeypatch, [*command, "--out", str(out)], "is not written over")
    assert out.read_text() == "kept"


def test_other_facts_than_the_data_was_built_from_stop_the_count(
    counts, built, facts_dir, monkeypatch
):
    kb, questions, command = built
    (questions.with_name("manifest.json")).write_text(json.dumps({"facts_sha256": "other"}))
    stops(counts, monkeypatch, command, "generation.jsonl was built from")
    questions.with_name("manifest.json").unlink()
    stops(counts, monkeypatch, command, "generation.jsonl was built from")
    (kb / "manifest.json").write_text(json.dumps({"facts_sha256": "other"}))
    stops(counts, monkeypatch, command, "kb was built from")


def test_a_page_changed_since_the_manifest_was_written_stops_the_count(counts, built, monkeypatch):
    kb, _, command = built
    (kb / "docs" / "towns" / "a-aaaaaa.md").write_text("Lite costs £10.")
    stops(counts, monkeypatch, command, "1 pages under .* are not the files the manifest")


def test_two_question_files_of_one_name_stop_the_count(counts, built, monkeypatch):
    _, questions, command = built
    stops(counts, monkeypatch, [*command, str(questions)], "have one name")


@pytest.mark.parametrize(
    ("row", "lacks"),
    [
        ({"id": "k-1", "split": "development", "answer": 0}, "key"),
        ({"id": "k-1", "split": "development", "key": "lookup:x"}, "answer"),
        ({"id": "k-1", "key": "lookup:x"}, "split"),
    ],
)
def test_a_file_whose_rows_lack_what_is_counted_from_stops_the_count(counts, tmp_path, row, lacks):
    file = tmp_path / "other.jsonl"
    file.write_text(json.dumps(row) + "\n")
    with pytest.raises(SystemExit, match=f"A row of other.jsonl has no {lacks}"):
        counts.read_questions(file)
    # A held-out row needs no answer: none is read from it.
    file.write_text(json.dumps({"id": "k-2", "split": "held_out", "key": "lookup:x"}) + "\n")
    assert counts.read_questions(file) == [{"id": "k-2", "split": "held_out", "key": "lookup:x"}]


# Questions to leave out

SCOPE = {"type": "out_of_scope", "expected": "decline", "answer": None}
EVERY_RULE = ["phone_totals", "trips_cheaper_by_the_cheapest_way"]
EVERY_RULE += ["unlisted_countries_asking_a_price", "out_of_scope_listed_by_hand"]


def of_every_kind(listed: str) -> list[dict]:
    """Questions that each rule for leaving out picks, and beside them ones it must not."""
    price = {"answer": 900, "answer_text": "£9.00"}
    return [
        question(1, "device-total:k1", answer=28800, answer_text="£288.00"),
        question(2, "trip:Canada:lite:10", answer=5000, answer_text="£50.00"),
        # Five days cost what the week does, and the same is not cheaper.
        question(3, "trip:Canada:lite:5", answer=2500, answer_text="£25.00"),
        decline(4, "unknown-country:Peru", CALL.format(n="Peru")),
        # The same answer key, asking a price the policy does not give.
        decline(5, "unknown-country:Peru", ROAM.format(n="Peru")),
        question(6, "out-of-scope:Will prices go up?", **SCOPE) | {"id": listed},
        # Out of scope as well, and not listed.
        question(7, "out-of-scope:Which laptop is best?", **SCOPE),
        question(8, "lookup:price", **price),
        question(9, "lookup:price", **price),
        question(10, "lookup:line-rental", answer=1200, answer_text="£12.00"),
        # Cheaper with the month, and its answer here is a list, which no rule scores.
        question(11, "trip:Canada:flex:14", answer=["a week", "a month"]),
        question(12, "device-total:k1", split="held_out"),
        question(13, "trip:Canada:flex:14", split="held_out"),
        # No roaming add-on for this plan, so nothing is cheaper.
        question(14, "trip:Canada:bare:14", split="held_out"),
        # Its wording is the one that asks a price the policy gives, and is not read.
        decline(15, "unknown-country:Peru", CALL.format(n="Peru"), split="held_out"),
        question(16, f"out-of-scope:{HELD_OUT_WORDING}", split="held_out", **SCOPE),
        question(17, "lookup:price", split="held_out"),
    ]


def test_the_questions_to_leave_out_are_picked_by_rule_and_by_split(counts, tmp_path, facts_dir):
    listed = counts.LISTED_OUT_OF_SCOPE[0]["id"]
    rows = asked(counts, tmp_path / "questions", of_every_kind(listed))
    areas = load_all(facts_dir)
    left = counts.left_out(rows, areas)
    assert list(counts.LEAVE_OUT) == EVERY_RULE and list(left["rules"]) == EVERY_RULE
    # A held-out question is picked only by the rules that take its answer key's id alone.
    assert left["rules_applied"] == {"development": EVERY_RULE, "held_out": EVERY_RULE[:2]}
    assert left["picked"] == {
        "development": dict(zip(EVERY_RULE, (1, 2, 1, 1), strict=True)),
        "held_out": {"phone_totals": 1, "trips_cheaper_by_the_cheapest_way": 1},
    }
    assert left["picked_by"] == {
        "k-1": ("development", "phone_totals"),
        "k-2": ("development", "trips_cheaper_by_the_cheapest_way"),
        "k-11": ("development", "trips_cheaper_by_the_cheapest_way"),
        "k-4": ("development", "unlisted_countries_asking_a_price"),
        listed: ("development", "out_of_scope_listed_by_hand"),
        "k-12": ("held_out", "phone_totals"),
        "k-13": ("held_out", "trips_cheaper_by_the_cheapest_way"),
    }
    # The development questions picked are the ones the counts list under each defect.
    in_development = {
        name: sorted(i for i, by in left["picked_by"].items() if by == ("development", name))
        for name in EVERY_RULE
    }
    policy = counts.policy_held("unlisted-countries", areas, [])
    unlisted = counts.unlisted_country_questions(rows, policy)["asks_a_price_the_policy_gives"]
    trips = counts.trip_questions(rows, areas)["cheaper_by_the_cheapest_way"]
    assert in_development == {
        "phone_totals": counts.phone_total_questions(rows, areas)["development"]["ids"],
        "trips_cheaper_by_the_cheapest_way": trips["development"]["ids"],
        "unlisted_countries_asking_a_price": unlisted["development"]["ids"],
        "out_of_scope_listed_by_hand": [listed],
    }
    # By the answer key's id alone, the development split is picked as the held-out one is.
    alone = counts.left_out(rows, areas, by_key_id_alone=True)
    assert alone["rules_applied"] == {"development": EVERY_RULE[:2], "held_out": EVERY_RULE[:2]}
    assert list(alone["rules"]) == EVERY_RULE[:2] == list(counts.BY_KEY_ID_ALONE)
    assert sorted(alone["picked_by"]) == ["k-1", "k-11", "k-12", "k-13", "k-2"]
    assert alone["picked"]["development"] == dict(zip(EVERY_RULE[:2], (1, 2), strict=True))
    assert alone["picked"]["held_out"] == left["picked"]["held_out"]


def test_the_listed_question_is_left_out_only_in_development_and_on_an_out_of_scope_key(
    counts, tmp_path, facts_dir
):
    listed = counts.LISTED_OUT_OF_SCOPE[0]["id"]
    areas = load_all(facts_dir)
    for number, row in enumerate(
        (
            question(1, f"out-of-scope:{HELD_OUT_WORDING}", split="held_out", **SCOPE),
            # Labelled anew as a question to answer: its key is no longer known to be wrong.
            question(1, "lookup:price-rise", answer=150),
        )
    ):
        rows = asked(counts, tmp_path / str(number), [row | {"id": listed}])
        left = counts.left_out(rows, areas)
        assert left["picked_by"] == {} and sum(left["picked"]["development"].values()) == 0


def test_the_rules_that_take_a_wording_are_not_asked_where_only_the_key_s_id_is_picked_by(
    counts, tmp_path, facts_dir
):
    # A file of retrieval questions holds no wording before styling.
    row = decline(1, "unknown-country:Peru", CALL.format(n="Peru"))
    del row["plain"]
    rows = asked(counts, tmp_path, [row, question(2, "device-total:k1")], "retrieval.jsonl")
    areas = load_all(facts_dir)
    with pytest.raises(SystemExit, match="no plain wording"):
        counts.left_out(rows, areas)
    assert sorted(counts.left_out(rows, areas, by_key_id_alone=True)["picked_by"]) == ["k-2"]


def test_two_rows_of_one_id_stop_the_leaving_out(counts, tmp_path, facts_dir):
    twice = [question(1, "device-total:k1"), question(1, "device-total:k1")]
    with pytest.raises(SystemExit, match="would not add up"):
        counts.left_out(asked(counts, tmp_path, twice), load_all(facts_dir))


def test_the_questions_to_leave_out_are_worked_out_from_the_file_as_it_is(
    counts, built, facts_dir, tmp_path
):
    _, questions, _ = built
    left = counts.to_leave_out(questions, facts_dir)
    assert left["made_from"] == {
        "facts": facts_hash(facts_dir),
        "questions": hashlib.sha256(questions.read_bytes()).hexdigest(),
    }
    assert sorted(left["picked_by"]) == ["k-1", "k-2", "k-3", "k-5"]
    assert left["picked_by"]["k-5"] == ("held_out", "phone_totals")
    alone = counts.to_leave_out(questions, facts_dir, by_key_id_alone=True)
    assert sorted(alone["picked_by"]) == ["k-1", "k-2", "k-5"]
    # Nothing is kept from one asking to the next: a file that has changed is read anew.
    lines = questions.read_text(encoding="utf-8").splitlines(keepends=True)
    questions.write_text("".join(lines[1:]), encoding="utf-8")
    again = counts.to_leave_out(questions, facts_dir)
    assert sorted(again["picked_by"]) == ["k-2", "k-3", "k-5"]
    assert again["made_from"]["questions"] != left["made_from"]["questions"]
    # Other facts than the file was built from pick nothing: the trip's cost is theirs.
    other = tmp_path / "other-facts"
    other.mkdir()
    (other / "mobile.yaml").write_text(FACTS.replace("price_pence: 2500", "price_pence: 2600"))
    with pytest.raises(SystemExit, match="is not the facts folder"):
        counts.to_leave_out(questions, other)


# A comparison and a report with those questions left out


@pytest.fixture(scope="module")
def compare():
    return script("compare_runs")


def ran(folder: Path, questions: list[dict], did: dict, made_from: str) -> dict[str, dict]:
    """A run folder: what the run did with each question, as (action, correct by rule)."""
    by_id = {row["id"]: row for row in questions}
    rows = {}
    for i, (action, correct) in did.items():
        asked_of = by_id[i]
        right = correct and action == "answer" and asked_of["split"] == "development"
        rows[i] = {
            "id": i,
            "type": asked_of["type"],
            "wording": "template",
            "failure": None,
            "expected": asked_of["expected"],
            "action": action,
            "right_action": action == asked_of["expected"],
            "correct": correct,
            "reply": f"That comes to {asked_of['answer_text']}." if right else "I am not sure.",
        }
    folder.mkdir(parents=True)
    made = {"inputs": {"questions": made_from}, "commits": ["abc"]}
    (folder / "run.json").write_text(json.dumps(made))
    (folder / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows.values()))
    return rows


@pytest.fixture
def compared(counts, tmp_path, facts_dir):
    """A question file built from the facts, two runs of its development questions and
    two of its held-out ones, and the command that compares the first two."""
    listed = counts.LISTED_OUT_OF_SCOPE[0]["id"]
    questions = tmp_path / "questions" / "generation.jsonl"
    questions.parent.mkdir()
    asked_of = of_every_kind(listed)
    questions.write_text("".join(json.dumps(row) + "\n" for row in asked_of))
    made = {"facts_sha256": facts_hash(facts_dir)}
    questions.with_name("manifest.json").write_text(json.dumps(made))
    did = {
        "before": {
            "k-1": ("answer", False), "k-2": ("answer", True), "k-3": ("answer", True),
            "k-4": ("hand_off", False), "k-5": ("hand_off", False), listed: ("decline", True),
            "k-7": ("decline", True), "k-8": ("answer", False), "k-9": ("answer", True),
            "k-10": ("answer", True), "k-11": ("answer", None),
        },
        "after": {
            "k-1": ("answer", True), "k-2": ("decline", False), "k-3": ("answer", True),
            "k-4": ("decline", True), "k-5": ("decline", True), listed: ("hand_off", False),
            "k-7": ("decline", True), "k-8": ("answer", True), "k-9": ("answer", True),
            "k-10": ("decline", False), "k-11": ("answer", None),
        },
        "held-out-before": {
            "k-12": ("answer", True), "k-13": ("answer", False), "k-14": ("answer", True),
            "k-15": ("decline", True), "k-16": ("decline", True), "k-17": ("answer", False),
        },
        "held-out-after": {
            "k-12": ("answer", False), "k-13": ("answer", True), "k-14": ("answer", True),
            "k-15": ("hand_off", False), "k-16": ("decline", True), "k-17": ("answer", True),
        },
    }  # fmt: skip
    runs = tmp_path / "runs"
    made_from = hashlib.sha256(questions.read_bytes()).hexdigest()
    rows = {name: ran(runs / name, asked_of, done, made_from) for name, done in did.items()}
    command = ["compare_runs.py", str(runs / "before"), str(runs / "after")]
    command += ["--questions", str(questions), "--facts", str(facts_dir)]
    return questions, runs, rows, command, listed


def printed(module, monkeypatch, capsys, command: list[str]) -> str:
    monkeypatch.setattr(sys, "argv", command)
    module.main()
    return capsys.readouterr().out


def kept(rows: dict[str, dict], *out: str) -> dict[str, dict]:
    return {i: row for i, row in rows.items() if i not in out}


SHORT = ("questions", "groups_resampled", "right_in_a_only", "right_in_b_only")


def test_a_comparison_is_given_again_with_the_questions_of_known_defects_left_out(
    compare, compared, monkeypatch, capsys
):
    questions, _, rows, command, listed = compared
    monkeypatch.setattr(compare, "commit", lambda: "abc-changed")
    plain_text = printed(compare, monkeypatch, capsys, command)
    plain = json.loads(plain_text)
    # Without the option nothing is added, and the comparison is on every question:
    # ten are scored in both runs, on eight answer keys, and the eleventh has a list for
    # its answer.
    assert "without_known_defects" not in plain
    assert [plain[name] for name in SHORT] == [10, 8, 3, 4]
    out = questions.parent.parent / "compared.json"
    text = printed(
        compare, monkeypatch, capsys, [*command, "--without-known-defects", "--out", str(out)]
    )
    assert out.read_text() == text
    result = json.loads(text)
    # The option adds its block at the end and changes nothing before it.
    block = result.pop("without_known_defects")
    assert list(result) == list(plain) and result == plain
    assert text.startswith(plain_text[: plain_text.rindex("}")].rstrip() + ",\n")
    assert block["read_with"].startswith(compare.defects.SECOND_FIGURE)
    for said in (
        "with one more listed by hand where every rule is applied",
        "not from any reply",
        "sensitivity reading and not a corrected score",
        "the one the acceptance rule uses. Nothing is decided on this one",
        "no target of the design is called met on it",
        "`picked_at_commit` is the commit of the code that picked them",
    ):
        assert said in block["read_with"]
    # The commit is the checkout's as the code is, so files that differ from it show.
    assert block["picked_at_commit"] == "abc-changed"
    assert list(block["rules"]) == EVERY_RULE
    assert block["rules_applied"] == {"development": EVERY_RULE, "held_out": EVERY_RULE[:2]}
    assert block["made_from"]["questions"] == hashlib.sha256(questions.read_bytes()).hexdigest()
    in_the_file = block["picked_in_the_question_file"]
    assert in_the_file["development"] == dict(zip(EVERY_RULE, (1, 2, 1, 1), strict=True))
    assert in_the_file["held_out"] == dict(zip(EVERY_RULE[:2], (1, 1), strict=True))
    # Five of the runs' questions are left out, one of them a question neither run was
    # scored on. No held-out question is among the runs' own.
    assert block["left_out"] == {
        "questions": 5,
        "scored_in_both_runs": 4,
        "by_rule": {
            "development": dict(zip(EVERY_RULE, (1, 2, 1, 1), strict=True)),
            "held_out": dict(zip(EVERY_RULE[:2], (0, 0), strict=True)),
        },
    }
    # What is left is compared as the whole was: six questions on five answer keys. Of
    # the seven questions the runs differ on, four were left out.
    assert [block[name] for name in SHORT] == [6, 5, 1, 2]
    out_of_it = ("k-1", "k-2", "k-4", "k-11", listed)
    left = [kept(rows[name], *out_of_it) for name in ("before", "after")]
    keys = compare.question_keys(questions)
    again = compare.compare(*left, keys)
    assert {name: block[name] for name in again} == again
    assert block["smallest_grouped_p"] == compare.SMALLEST_P
    assert block["by_what_was_expected"] == compare.by_what_was_expected(*left, keys)
    assert block["by_what_was_expected"]["decline"]["questions"] == 2
    assert list(block) == [
        "read_with", "rules", "rules_applied", "made_from", "picked_at_commit",
        "picked_in_the_question_file", "left_out", *again, "smallest_grouped_p",
        "by_what_was_expected",
    ]  # fmt: skip
    # No question's id is written in the block, whichever split it is of.
    assert not any(f'"{row["id"]}"' in json.dumps(block) for row in of_every_kind(listed))
    # By the answer key's id alone, the unlisted country and the listed question stay in.
    alone = json.loads(
        printed(
            compare,
            monkeypatch,
            capsys,
            [*command, "--without-known-defects", "--key-id-rules-alone"],
        )
    )
    block = alone.pop("without_known_defects")
    assert alone == plain
    assert block["rules_applied"] == {"development": EVERY_RULE[:2], "held_out": EVERY_RULE[:2]}
    assert list(block["rules"]) == EVERY_RULE[:2]
    assert block["left_out"]["by_rule"]["development"] == dict(
        zip(EVERY_RULE[:2], (1, 2), strict=True)
    )
    assert (block["left_out"]["questions"], block["left_out"]["scored_in_both_runs"]) == (3, 2)
    assert [block[name] for name in SHORT] == [8, 6, 2, 3]
    left = [kept(rows[name], "k-1", "k-2", "k-11") for name in ("before", "after")]
    again = compare.compare(*left, keys)
    assert {name: block[name] for name in again} == again
    # A question only one run holds is not among those counted as left out.
    fewer = compare.without_known_defects(
        rows["before"],
        kept(rows["after"], "k-1"),
        keys,
        compare.defects.to_leave_out(questions, Path(command[-1])),
    )
    assert (fewer["left_out"]["questions"], fewer["left_out"]["scored_in_both_runs"]) == (4, 3)
    assert fewer["left_out"]["by_rule"]["development"]["phone_totals"] == 0
    assert fewer["questions"] == 6


def test_runs_of_both_splits_are_not_given_one_figure_by_two_sets_of_rules(compare):
    rows = {i: {"correct": True} for i in ("d-1", "d-2", "h-1")}
    left = {
        "picked_by": {"d-1": ("development", "phone_totals"), "h-1": ("held_out", "phone_totals")},
        "held_out": {"h-1"},
        "rules_applied": {
            "development": ["phone_totals", "unlisted_countries_asking_a_price"],
            "held_out": ["phone_totals"],
        },
    }
    with pytest.raises(SystemExit, match="both splits"):
        compare.without_known_defects(rows, rows, None, left)
    # By the same rules for both splits the figure is one thing, so this stop is passed:
    # the next one is reached, here because every row but one is picked and that one is
    # taken out of both runs.
    alike = left | {
        "rules_applied": {"development": ["phone_totals"], "held_out": ["phone_totals"]}
    }
    both = {i: rows[i] for i in ("d-1", "h-1")}
    with pytest.raises(SystemExit, match="nothing to compare"):
        compare.without_known_defects(both, both, None, alike)
    # Runs of one split are not stopped either, whichever rules the other split has.
    one = {"d-1": rows["d-1"]}
    with pytest.raises(SystemExit, match="nothing to compare"):
        compare.without_known_defects(one, one, None, left)


def test_a_held_out_comparison_leaves_out_by_the_answer_key_s_id_alone(
    compare, compared, monkeypatch, capsys
):
    questions, runs, rows, command, _ = compared
    command = [
        command[0],
        str(runs / "held-out-before"),
        str(runs / "held-out-after"),
        *command[3:],
    ]
    plain = json.loads(printed(compare, monkeypatch, capsys, command))
    assert [plain[name] for name in SHORT] == [6, 6, 2, 2]
    text = printed(compare, monkeypatch, capsys, [*command, "--without-known-defects"])
    result = json.loads(text)
    block = result.pop("without_known_defects")
    assert result == plain
    # The phone total and the trip are left out. The question on an unlisted country is
    # not, though its wording asks a price: a held-out question's wording is not read.
    assert block["rules_applied"]["held_out"] == EVERY_RULE[:2]
    assert block["left_out"] == {
        "questions": 2,
        "scored_in_both_runs": 2,
        "by_rule": {
            "development": dict(zip(EVERY_RULE, (0, 0, 0, 0), strict=True)),
            "held_out": dict(zip(EVERY_RULE[:2], (1, 1), strict=True)),
        },
    }
    assert [block[name] for name in SHORT] == [4, 4, 1, 1]
    left = [kept(rows[name], "k-12", "k-13") for name in ("held-out-before", "held-out-after")]
    again = compare.compare(*left, compare.question_keys(questions))
    assert {name: block[name] for name in again} == again
    # Nothing a held-out question asks, and no held-out id, is in what is written.
    assert HELD_OUT_WORDING not in text
    assert not any(f'"k-{number}"' in json.dumps(block) for number in range(12, 18))
    # The rules for the key's id alone are the ones it was already left with.
    alone = json.loads(
        printed(
            compare,
            monkeypatch,
            capsys,
            [*command, "--without-known-defects", "--key-id-rules-alone"],
        )
    )["without_known_defects"]
    assert alone["left_out"]["by_rule"]["held_out"] == block["left_out"]["by_rule"]["held_out"]
    assert {name: alone[name] for name in again} == again


def test_the_questions_are_left_out_of_the_comparison_with_hand_offs_counted_too(
    compare, compared, monkeypatch, capsys
):
    questions, _, rows, command, listed = compared
    lenient = [*command, "--hand-off-on-a-decline-counts"]
    one = json.loads(printed(compare, monkeypatch, capsys, lenient))
    without = json.loads(
        printed(compare, monkeypatch, capsys, [*command, "--without-known-defects"])
    )
    text = printed(compare, monkeypatch, capsys, [*lenient, "--without-known-defects"])
    both = json.loads(text)
    # Each option's block is what it is alone, and the one with questions left out is last.
    assert list(both) == [*one, "without_known_defects"]
    block = both.pop("without_known_defects")
    assert both == one
    # Inside it, the comparison with hand-offs counted is made on the rows that are left.
    inner = block.pop("if_a_hand_off_on_a_decline_counts")
    assert block == without["without_known_defects"]
    out_of_it = ("k-1", "k-2", "k-4", "k-11", listed)
    left = [kept(rows[name], *out_of_it) for name in ("before", "after")]
    assert inner == compare.with_hand_offs_counted(*left, compare.question_keys(questions))
    # On every question the two hand-offs before and the one after are counted right.
    # With the questions left out, the one hand-off left is the first run's.
    whole = one["if_a_hand_off_on_a_decline_counts"]
    assert whole["hand_offs_on_a_question_to_decline"] == {"a": 2, "b": 1}
    assert [whole[name] for name in SHORT] == [10, 8, 2, 2]
    assert inner["hand_offs_on_a_question_to_decline"] == {"a": 1, "b": 0}
    assert [inner[name] for name in SHORT] == [6, 5, 1, 1]
    # The same in the other order of the options, and by the key's id alone.
    turned = [*command, "--without-known-defects", "--hand-off-on-a-decline-counts"]
    assert printed(compare, monkeypatch, capsys, turned) == text
    alone = json.loads(printed(compare, monkeypatch, capsys, [*turned, "--key-id-rules-alone"]))
    inner = alone["without_known_defects"]["if_a_hand_off_on_a_decline_counts"]
    assert inner["hand_offs_on_a_question_to_decline"] == {"a": 2, "b": 1}
    assert [inner[name] for name in SHORT] == [8, 6, 1, 1]


def test_the_questions_are_left_out_of_runs_scored_by_one_key(
    compare, compared, monkeypatch, capsys
):
    questions, runs, rows, command, listed = compared
    asked_of = of_every_kind(listed)
    # The first run again, as made from an earlier build of the question file. Its reply
    # to one question holds the value of today's key, and was marked wrong by the old one.
    old = runs / "old-before"
    ran(
        old,
        asked_of,
        {i: (row["action"], row["correct"]) for i, row in rows["before"].items()},
        "an earlier file",
    )
    lines = [json.loads(line) for line in (old / "results.jsonl").read_text().splitlines()]
    lines = [
        row | {"reply": "That comes to £9.00."} if row["id"] == "k-8" else row for row in lines
    ]
    (old / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in lines))
    command = [command[0], str(old), *command[2:], "--without-known-defects"]
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit, match="different question files"):
        compare.main()
    result = json.loads(printed(compare, monkeypatch, capsys, [*command, "--one-key"]))
    assert (
        result["answer_keys"]["scored_with"] == hashlib.sha256(questions.read_bytes()).hexdigest()
    )
    block = result["without_known_defects"]
    # Scored by the one file, the runs no longer differ on that question, in the whole
    # comparison or with questions left out; the rows left out are the same five.
    assert [result[name] for name in SHORT] == [10, 8, 3, 3]
    assert (block["left_out"]["questions"], block["left_out"]["scored_in_both_runs"]) == (5, 4)
    assert [block[name] for name in SHORT] == [6, 5, 1, 1]
    scored = [
        compare.scored_by(compare.load(folder), questions) for folder in (old, runs / "after")
    ]
    left = [kept(side, "k-1", "k-2", "k-4", "k-11", listed) for side in scored]
    again = compare.compare(*left, compare.question_keys(questions))
    assert {name: block[name] for name in again} == again
    # With hand-offs counted as well, all three options together.
    every = json.loads(
        printed(
            compare,
            monkeypatch,
            capsys,
            [*command, "--one-key", "--hand-off-on-a-decline-counts"],
        )
    )
    inner = every["without_known_defects"].pop("if_a_hand_off_on_a_decline_counts")
    assert every["without_known_defects"] == block
    assert inner == compare.with_hand_offs_counted(*left, compare.question_keys(questions))
    assert [inner[name] for name in SHORT] == [6, 5, 1, 0]


def test_leaving_questions_out_stops_where_they_cannot_be_picked_for_the_runs(
    compare, compared, facts_dir, tmp_path, monkeypatch
):
    questions, runs, rows, command, listed = compared

    def stops(command: list[str], message: str) -> None:
        monkeypatch.setattr(sys, "argv", command)
        with pytest.raises(SystemExit, match=message):
            compare.main()

    # The second option only says how the first picks.
    stops([*command, "--key-id-rules-alone"], "give both")
    # Both runs made from one question file, and another given to pick the questions in.
    asked_of = of_every_kind(listed)
    for name in ("before", "after"):
        done = {i: (row["action"], row["correct"]) for i, row in rows[name].items()}
        ran(runs / f"other-{name}", asked_of, done, "another file")
    others = [command[0], str(runs / "other-before"), str(runs / "other-after"), *command[3:]]
    monkeypatch.setattr(sys, "argv", others)
    compare.main()
    stops([*others, "--without-known-defects"], "The runs were not made from")
    # Facts the question file was not built from.
    other = tmp_path / "other-facts"
    other.mkdir()
    (other / "mobile.yaml").write_text(FACTS.replace("price_pence: 2500", "price_pence: 2600"))
    stops([*command[:-1], str(other), "--without-known-defects"], "is not the facts folder")
    # Runs that hold nothing but questions that are left out.
    only = {"k-1": ("answer", True), "k-2": ("answer", False)}
    made_from = hashlib.sha256(questions.read_bytes()).hexdigest()
    for name in ("only-before", "only-after"):
        ran(runs / name, asked_of, only, made_from)
    few = [command[0], str(runs / "only-before"), str(runs / "only-after"), *command[3:]]
    stops([*few, "--without-known-defects"], "there is nothing to compare")


def summarised(folder: Path, **changes) -> None:
    """The summary a run writes of its saved rows, with the record of what it was made from."""
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    made = json.loads((folder / "run.json").read_text())
    summary = summarise(rows) | {"produced_by": made} | changes
    (folder / "summary.json").write_text(json.dumps(summary))


def test_the_report_gives_each_run_again_with_the_questions_of_known_defects_left_out(
    compared, facts_dir, tmp_path, monkeypatch, capsys
):
    report = script("build_report")
    questions, runs, rows, _, listed = compared
    asked_of = of_every_kind(listed)
    done = {i: (row["action"], row["correct"]) for i, row in rows["after"].items()}
    # A run made from another build of the question file, one with no record of what it
    # was made from, one whose rows were changed after its summary was written, and one
    # whose rows are gone.
    ran(runs / "earlier", asked_of, done, "an earlier file")
    ran(runs / "unrecorded", asked_of, done, "")
    ran(runs / "changed", asked_of, done, hashlib.sha256(questions.read_bytes()).hexdigest())
    ran(runs / "gone", asked_of, done, hashlib.sha256(questions.read_bytes()).hexdigest())
    # A run of the first run's development questions and one held-out question beside
    # them, which no rule picks.
    mixed = {i: (row["action"], row["correct"]) for i, row in rows["before"].items()}
    mixed |= {"k-17": ("answer", False)}
    ran(runs / "mixed", asked_of, mixed, hashlib.sha256(questions.read_bytes()).hexdigest())
    for folder in sorted(runs.iterdir()):
        summarised(folder, **({"produced_by": None} if folder.name == "unrecorded" else {}))
    changed = runs / "changed" / "results.jsonl"
    changed.write_text(changed.read_text().replace('"correct": true', '"correct": false', 1))
    (runs / "gone" / "results.jsonl").unlink()
    text = report.build(runs, questions, facts_dir)
    second = text[text.index("### Correct, with the questions of known defects left out") :]
    lines = {
        line.split("|")[1].strip(): [cell.strip() for cell in line.split("|")[2:-1]]
        for line in second.splitlines()
        if line.startswith("| ")
    }
    assert lines["Run"] == [
        "Correct, of every question scored",
        "Left out",
        "Correct, with them left out",
        "Left out by the answer key's id alone",
        "Correct, with those left out",
    ]
    # Of the ten questions scored the first run has six right. Five questions are left
    # out, one of them unscored, and of the six scored that are left it has four right.
    # By the answer key's id alone three are left out, and five of eight are right.
    every = (
        "5 (phone totals 1, trips cheaper by the cheapest way 2, "
        "unlisted countries asking a price 1, out of scope listed by hand 1)"
    )
    alone = "3 (phone totals 1, trips cheaper by the cheapest way 2)"
    assert lines["before"] == [
        "6 of 10 (60.0%)", every, "4 of 6 (66.7%)", alone, "5 of 8 (62.5%)",
    ]  # fmt: skip
    assert lines["after"] == [
        "7 of 10 (70.0%)", every, "5 of 6 (83.3%)", alone, "6 of 8 (75.0%)",
    ]  # fmt: skip
    # A held-out run has a figure only by the two rules its questions are picked by, so
    # that it is never set under every rule beside a development run's. Its question on
    # an unlisted country stays in.
    held_out = "2 (phone totals 1, trips cheaper by the cheapest way 1)"
    assert lines["held-out-before"] == [
        "4 of 6 (66.7%)", "n/a", "n/a", held_out, "3 of 4 (75.0%)",
    ]  # fmt: skip
    assert lines["held-out-after"] == [
        "4 of 6 (66.7%)", "n/a", "n/a", held_out, "3 of 4 (75.0%)",
    ]  # fmt: skip
    # One held-out question among a run's rows is enough, picked or not: the rest are
    # the first run's, and by the key's id alone the figure is that run's and one more
    # question, which was answered wrongly.
    assert lines["mixed"] == ["6 of 11 (54.5%)", "n/a", "n/a", alone, "5 of 9 (55.6%)"]
    # A run that cannot be matched to the questions picked shows no figure, not a wrong one.
    for name in ("earlier", "unrecorded", "changed", "gone"):
        assert lines[name] == ["n/a"] * 5
    # The first figure is the one the main table shows, which is not changed.
    main = report.answering(
        {
            path.parent.name: json.loads(path.read_text())
            for path in sorted(runs.glob("*/summary.json"))
        }
    )
    assert main in text and "| 60.0% |" in main
    assert text.index(main) < text.index(second)
    assert report.defects.SECOND_FIGURE in second
    for said in (
        "with one more listed by hand where every rule is applied",
        "not from any reply",
        "sensitivity reading and not a corrected score",
        "the one the acceptance rule uses. Nothing is decided on this one",
        "no target of the design is called met on it.",
        "the only columns with a figure for a run that holds a held-out question",
        f"the rules pick {every} development questions",
        "and 2 (phone totals 1, trips cheaper by the cheapest way 1) held-out ones",
        "- phone totals: The answer key's id starts 'device-total:'.",
    ):
        assert said in second
    assert HELD_OUT_WORDING not in text
    assert not any(f"k-{number}" in text for number in range(1, 18)) and listed not in text
    # Of a run's saved rows only each id and mark is held: no question, action or reply.
    summary = json.loads((runs / "held-out-before" / "summary.json").read_text())
    made_from = hashlib.sha256(questions.read_bytes()).hexdigest()
    held = report.saved_rows(runs / "held-out-before", summary, made_from)
    assert held == [
        {"id": i, "correct": row["correct"]} for i, row in rows["held-out-before"].items()
    ]
    # The command gives the same report.
    command = ["build_report.py", "--runs", str(runs), "--questions", str(questions)]
    monkeypatch.setattr(sys, "argv", [*command, "--facts", str(facts_dir)])
    report.main()
    assert capsys.readouterr().out == text + "\n"
    # Where no question can be picked, no run has a second figure, and the report says why.
    other = tmp_path / "other-facts"
    other.mkdir()
    (other / "mobile.yaml").write_text(FACTS.replace("price_pence: 2500", "price_pence: 2600"))
    for given, why in (
        ((questions, other), "is not the facts folder"),
        ((questions.with_name("missing.jsonl"), facts_dir), "the question file was not found"),
        ((None, None), "the question file was not found"),
    ):
        none = report.build(runs, *given)
        assert main in none and "No question was picked to leave out: " in none
        assert why in none.split("No question was picked to leave out: ")[1]
        assert none.count("| n/a | n/a | n/a | n/a | n/a |") == len(lines) - 1
        # A file or folder is named by its name alone, not by where it is on this machine.
        assert str(tmp_path) not in none and str(tmp_path.resolve()) not in none
    assert (
        "other-facts is not the facts folder generation.jsonl was built from (by manifest.json)"
        in report.build(runs, questions, other)
    )
    # A report of no answering run has no such table.
    for folder in runs.iterdir():
        (folder / "summary.json").unlink()
    assert "known defects" not in report.build(runs, questions, facts_dir)
