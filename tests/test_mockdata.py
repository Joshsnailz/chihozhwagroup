"""The mock customers are repeatable and agree with the facts they were generated from.

What the generator gives is checked with no database. How the rows agree with the facts is
read with SQL from a database seeded with them, so those tests need PostgreSQL.
"""

import datetime as dt
from pathlib import Path

import pytest
from pg import seeded_world, skip_without_server

from chihozhwagroup.db import Database, drop_database
from chihozhwagroup.facts import load_all
from chihozhwagroup.mockdata import (
    DEFAULT_CUSTOMERS,
    DEFAULT_SEED,
    SECTIONS,
    content_hash,
    describe,
    generate,
    value_on,
)

FACTS = Path(__file__).parent.parent / "facts"
CUSTOMERS = 1500
SEED = 7

# The hash of every generated row, for the facts as they are: a small world, and the world
# the app and the evaluation runs are seeded with. Saved runs and the task files name these
# customers by id, so a change to the generator, to the facts or to the library the names
# come from that moves either hash has to be made on purpose.
SMALL_WORLD = (200, 7, "aeabf833ddc6f02e9ba91fa72638556585dac007833bd0c280a07a2f189ea9e9")
DEFAULT_WORLD = (
    DEFAULT_CUSTOMERS,
    DEFAULT_SEED,
    "34a8e49ce14867e4650a2769497e02b36c05bff477aea4e2f8e5a78518ed5668",
)


@pytest.fixture(scope="module")
def built() -> dict:
    return describe(generate(FACTS, CUSTOMERS, SEED), FACTS, SEED)


@pytest.fixture(scope="module")
def db():
    """The same world in a database. No test here writes to it."""
    skip_without_server()
    url = seeded_world(customers=CUSTOMERS, seed=SEED)
    world = Database(url)
    yield world
    world.close()
    drop_database(url)


@pytest.fixture(scope="module")
def areas() -> dict:
    return {facts.area: facts for facts in load_all(FACTS)}


def one(db, sql: str):
    return db.execute(sql).fetchone()[0]


def values(db, sql: str, *given) -> list[tuple]:
    """Each row as a tuple, in the order of the columns selected."""
    return [tuple(row.values()) for row in db.execute(sql, given)]


# Repeatable


@pytest.mark.parametrize(("customers", "seed", "pinned"), [SMALL_WORLD, DEFAULT_WORLD])
def test_the_generated_rows_are_the_pinned_ones(customers, seed, pinned):
    assert content_hash(generate(FACTS, customers, seed).rows) == pinned


def test_same_seed_gives_the_same_rows(built):
    again = describe(generate(FACTS, CUSTOMERS, SEED), FACTS, SEED)
    assert again == built


def test_different_seed_gives_different_rows(built):
    other = describe(generate(FACTS, CUSTOMERS, SEED + 1), FACTS, SEED + 1)
    assert other["content_sha256"] != built["content_sha256"]


def test_the_counts_described_match_the_tables(built, db):
    for table, count in built["rows"].items():
        assert one(db, f"select count(*) from {table}") == count
    assert built["rows"]["customers"] == CUSTOMERS
    record = db.execute("select * from build").fetchone()
    assert record["content_sha256"] == built["content_sha256"]
    assert record["facts_sha256"] == built["facts_sha256"]


# Nothing that could belong to a real person


def test_identifiers_cannot_be_real(db):
    assert one(db, "select count(*) from mobile_lines where phone_number not like '06%'") == 0
    assert one(db, "select count(*) from customers where email not like '%@example.com'") == 0
    assert one(db, "select count(*) from customers where billing_postcode not like 'X%'") == 0
    assert one(db, "select count(*) from broadband_services where postcode not like 'X%'") == 0


def test_account_holders_are_adults(db, areas):
    oldest_birthday = areas["mobile"].as_of.replace(year=areas["mobile"].as_of.year - 18)
    assert one(db, "select max(date_of_birth) from customers") <= oldest_birthday.isoformat()


# Agreement with the facts


def test_every_reference_to_the_facts_exists(db, areas):
    plans = {plan.id for plan in areas["mobile"].plans}
    broadband = {plan.id for plan in areas["broadband"].broadband_plans}
    towns = {town.id for town in areas["coverage"].coverage_areas}
    devices = {device.id for device in areas["devices"].devices}
    promotions = {promotion.id for promotion in areas["promotions"].promotions}
    priorities = {priority.id for priority in areas["tickets"].ticket_priorities}

    def column(sql: str) -> set:
        return {row[0] for row in db.execute(sql) if row[0] is not None}

    assert column("select plan_id from mobile_lines") <= plans
    assert column("select plan_id from broadband_services") <= broadband
    assert column("select town_id from customers") <= towns
    assert column("select town_id from outages") <= towns
    assert column("select device_id from mobile_lines") <= devices
    assert column("select promotion_id from mobile_lines") <= promotions
    assert column("select promotion_id from broadband_services") <= promotions
    assert column("select priority from tickets") <= priorities


def test_every_bill_item_names_a_real_fact_with_the_right_amount(db, areas):
    atoms = {atom.id: atom.value for facts in areas.values() for atom in facts.atoms()}
    checked = 0
    for row in db.execute(
        "select section, description, quantity, amount_pence, fact_id from bill_items"
    ):
        assert row["fact_id"] in atoms
        value = atoms[row["fact_id"]]
        if row["section"] in ("add-ons", "fees", "charges outside the plan"):
            assert row["amount_pence"] == value * row["quantity"]
            checked += 1
        elif row["section"] == "credits and refunds":
            assert row["amount_pence"] == -value
            checked += 1
    assert checked > 500


def test_plan_charge_is_the_price_on_the_bill_date(db, areas):
    plans = {plan.id: plan for plan in areas["mobile"].plans}
    plans |= {plan.id: plan for plan in areas["broadband"].broadband_plans}
    rows = db.execute(
        """select i.amount_pence, i.fact_id, b.bill_date from bill_items i join bills b using (bill_id)
           where i.section = 'plan charges' and i.description like '%month in advance'"""
    ).fetchall()
    assert rows
    for row in rows:
        plan = plans[row["fact_id"].split(".")[1]]
        on_the_day = value_on(plan, "monthly_price_pence", dt.date.fromisoformat(row["bill_date"]))
        assert row["amount_pence"] == on_the_day


def test_part_month_is_charged_by_the_day(db, areas):
    plans = {plan.id: plan for plan in areas["mobile"].plans}
    plans |= {plan.id: plan for plan in areas["broadband"].broadband_plans}
    rows = db.execute(
        """select amount_pence, quantity, fact_id from bill_items
           where section = 'plan charges' and description like '% days from %'"""
    ).fetchall()
    assert rows
    for row in rows:
        price = plans[row["fact_id"].split(".")[1]].monthly_price_pence
        assert row["amount_pence"] == price * row["quantity"] // 30
        assert 0 < row["quantity"] <= 31


def test_bill_total_is_the_sum_of_its_items_and_includes_vat(db):
    wrong = one(
        db,
        """select count(*) from bills b where total_pence !=
           (select sum(amount_pence) from bill_items i where i.bill_id = b.bill_id)""",
    )
    assert wrong == 0
    assert one(db, "select count(*) from bills where total_pence <= 0") == 0
    for total, vat in values(db, "select total_pence, vat_included_pence from bills"):
        assert vat == round(total * 20 / 120)


def test_bill_items_are_in_the_order_the_facts_give(db):
    order = {section: i for i, section in enumerate(SECTIONS)}
    previous: tuple[str, int] | None = None
    for bill_id, section in values(
        db, "select bill_id, section from bill_items order by bill_id, position"
    ):
        if previous and previous[0] == bill_id:
            assert order[section] >= previous[1]
        previous = (bill_id, order[section])


def test_due_date_is_the_grace_period_after_the_bill_date(db):
    for bill_date, due_date in values(db, "select bill_date, due_date from bills"):
        assert dt.date.fromisoformat(due_date) - dt.date.fromisoformat(bill_date) == dt.timedelta(
            14
        )


def test_bill_status_agrees_with_the_dates(db, areas):
    today = areas["mobile"].as_of.isoformat()
    assert one(db, "select count(*) from bills where status = 'paid' and paid_on is null") == 0
    assert one(db, "select count(*) from bills where status != 'paid' and paid_on is not null") == 0
    assert one(db, f"select count(*) from bills where paid_on > '{today}'") == 0
    assert one(db, f"select count(*) from bills where status = 'due' and due_date < '{today}'") == 0
    assert (
        one(db, f"select count(*) from bills where status = 'overdue' and due_date >= '{today}'")
        == 0
    )


def test_late_fee_follows_a_bill_that_was_paid_late_or_not_at_all(db):
    rows = values(
        db,
        """select b.customer_id, b.bill_date from bill_items i join bills b using (bill_id)
           where i.fact_id = 'fee.late-payment.amount_pence'""",
    )
    assert rows
    for customer_id, bill_date in rows:
        before = db.execute(
            """select status, paid_on, due_date from bills
               where customer_id = ? and bill_date < ? order by bill_date desc limit 1""",
            (customer_id, bill_date),
        ).fetchone()
        assert before["status"] == "overdue" or before["paid_on"] > before["due_date"]


def test_services_are_restricted_exactly_when_a_bill_is_30_days_unpaid(db, areas):
    cutoff = (areas["mobile"].as_of - dt.timedelta(days=30)).isoformat()
    owing = {
        row[0]
        for row in db.execute(
            f"select customer_id from bills where status = 'overdue' and bill_date <= '{cutoff}'"
        )
    }
    assert owing
    for table in ("mobile_lines", "broadband_services"):
        for customer_id, status in values(db, f"select customer_id, status from {table}"):
            if status != "blocked":
                assert (status == "restricted") == (customer_id in owing)


def test_withdrawn_plans_were_only_sold_while_on_sale(db, areas):
    plans = {plan.id: plan for plan in areas["mobile"].plans}
    plans |= {plan.id: plan for plan in areas["broadband"].broadband_plans}
    for table in ("mobile_lines", "broadband_services"):
        for plan_id, start in values(db, f"select plan_id, contract_start from {table}"):
            sold = value_on(plans[plan_id], "open_to_new_customers", dt.date.fromisoformat(start))
            assert sold


def test_broadband_plan_is_available_in_the_customers_town(db, areas):
    plans = {plan.id: plan for plan in areas["broadband"].broadband_plans}
    towns = {town.id: town for town in areas["coverage"].coverage_areas}
    rows = values(
        db,
        "select s.plan_id, c.town_id from broadband_services s join customers c using (customer_id)",
    )
    assert rows
    for plan_id, town_id in rows:
        fastest = plans[towns[town_id].fastest_broadband_plan]
        assert plans[plan_id].download_mbps <= fastest.download_mbps
        if not towns[town_id].full_fibre_available:
            assert plans[plan_id].technology == "part_fibre"


def test_data_used_never_passes_the_allowance(db, areas):
    plans = {plan.id: plan for plan in areas["mobile"].plans}
    at_the_limit = 0
    for plan_id, used in values(db, "select plan_id, data_used_gb from mobile_lines"):
        allowance = plans[plan_id].data_gb
        if allowance != "unlimited":
            assert used <= allowance
            at_the_limit += used == allowance
    assert at_the_limit


def test_promotion_was_open_when_the_service_started(db, areas):
    promotions = {promotion.id: promotion for promotion in areas["promotions"].promotions}
    found = 0
    for table in ("mobile_lines", "broadband_services"):
        for promotion_id, plan_id, start in values(
            db,
            f"select promotion_id, plan_id, contract_start from {table} where promotion_id is not null",
        ):
            promotion = promotions[promotion_id]
            assert plan_id in promotion.applies_to
            assert promotion.starts_on <= dt.date.fromisoformat(start) <= promotion.ends_on
            found += 1
    assert found


def test_ticket_targets_come_from_the_priority(db, areas):
    priorities = {priority.id: priority for priority in areas["tickets"].ticket_priorities}
    rows = db.execute(
        "select ticket_id, priority, opened_at, first_response_due_at, resolution_due_at from tickets"
    ).fetchall()
    assert rows
    for row in rows:
        opened = dt.datetime.fromisoformat(row["opened_at"])
        target = priorities[row["priority"]]
        assert dt.datetime.fromisoformat(row["first_response_due_at"]) - opened == dt.timedelta(
            hours=target.first_response_hours
        )
        assert dt.datetime.fromisoformat(row["resolution_due_at"]) - opened == dt.timedelta(
            hours=target.resolution_hours
        )
        assert len(row["ticket_id"]) == 8
        assert row["ticket_id"][:2].isalpha()
        assert row["ticket_id"][2:].isdigit()


def test_urgent_priority_is_only_for_vulnerable_customers(db):
    assert (
        one(
            db,
            """select count(*) from tickets t join customers c using (customer_id)
               where t.priority = 'p1' and not c.vulnerable""",
        )
        == 0
    )


def test_outages_cover_current_past_and_planned(db, areas):
    now = dt.datetime.combine(areas["mobile"].as_of, dt.time(12)).isoformat(timespec="minutes")
    current = one(
        db, f"select count(*) from outages where started_at <= '{now}' and resolved_at is null"
    )
    assert current >= 1
    assert one(db, "select count(*) from outages where resolved_at is not null") >= 1
    assert (
        one(
            db, "select count(*) from outages where expected_fix_at is null and resolved_at is null"
        )
        >= 1
    )
    planned = values(db, "select started_at, expected_fix_at from outages where planned")
    assert planned
    for started, finishes in planned:
        start = dt.datetime.fromisoformat(started)
        assert (start.hour, dt.datetime.fromisoformat(finishes).hour) == (0, 6)
        assert (start.date() - areas["mobile"].as_of).days >= 7
