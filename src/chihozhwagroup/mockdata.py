"""Build the mock customer database from the facts.

Every customer, line, bill, outage and ticket is invented and generated from one seed,
so the same command gives the same database. Nothing here is a second source of truth:
plan prices, fees, allowances and targets are read from the facts, and each bill item
names the fact that fixes its amount, so an explanation of a bill can be checked by
code.

Identifiers that could belong to a real person are made impossible on purpose:

- Phone numbers start with 06, a range that is not in use in the UK.
- Postcodes start with X, which no UK postcode area does.
- Email addresses are at example.com, a domain reserved for examples.

Names come from Faker, and may match real names by chance.

Run with: uv run python -m chihozhwagroup.mockdata --out data/mock
"""

import argparse
import datetime as dt
import hashlib
import json
import random
import sqlite3
import string
from pathlib import Path
from typing import Any

from faker import Faker

from chihozhwagroup.config import data_path
from chihozhwagroup.facts import CoverageArea, Entity, Facts, load_all

DEFAULT_SEED = 20261201
DEFAULT_CUSTOMERS = 10_000
BILLS_PER_CUSTOMER = 3
NOON = dt.time(12, 0)

SCHEMA = """
create table customers (
    customer_id text primary key,
    full_name text not null,
    date_of_birth text not null,
    email text not null,
    town_id text not null,
    billing_postcode text not null,
    joined_on text not null,
    bill_day integer not null,
    pays_by text not null check (pays_by in ('direct_debit', 'card')),
    paper_bill integer not null,
    vulnerable integer not null,
    marketing_opt_in integer not null
);
create table mobile_lines (
    line_id text primary key,
    customer_id text not null references customers,
    phone_number text not null unique,
    plan_id text not null,
    status text not null check (status in ('active', 'restricted', 'blocked')),
    sim_type text not null check (sim_type in ('plastic', 'esim')),
    roaming_enabled integer not null,
    international_calls_barred integer not null,
    spend_cap_pence integer not null,
    data_used_gb real not null,
    device_id text,
    promotion_id text,
    contract_start text not null,
    contract_end text not null
);
create table broadband_services (
    service_id text primary key,
    customer_id text not null references customers,
    plan_id text not null,
    status text not null check (status in ('active', 'restricted')),
    postcode text not null,
    router_serial text not null unique,
    last_line_test_mbps integer not null,
    promotion_id text,
    contract_start text not null,
    contract_end text not null
);
create table subscriptions (
    service_ref text not null,
    product_kind text not null check (product_kind in ('add-on', 'extra')),
    product_id text not null,
    started_on text not null,
    primary key (service_ref, product_id)
);
create table bills (
    bill_id text primary key,
    customer_id text not null references customers,
    bill_date text not null,
    due_date text not null,
    total_pence integer not null,
    vat_included_pence integer not null,
    status text not null check (status in ('paid', 'due', 'overdue', 'disputed')),
    paid_on text
);
create table bill_items (
    bill_id text not null references bills,
    position integer not null,
    section text not null,
    service_ref text,
    description text not null,
    quantity integer not null,
    amount_pence integer not null,
    fact_id text,
    primary key (bill_id, position)
);
create table outages (
    outage_id text primary key,
    service text not null check (service in ('mobile', 'broadband')),
    town_id text not null,
    postcode_district text not null,
    planned integer not null,
    started_at text not null,
    expected_fix_at text,
    resolved_at text,
    cause text
);
create table tickets (
    ticket_id text primary key,
    customer_id text not null references customers,
    service_ref text,
    category text not null,
    priority text not null,
    status text not null check (status in ('open', 'in_progress', 'resolved', 'closed')),
    opened_at text not null,
    first_response_due_at text not null,
    resolution_due_at text not null,
    resolved_at text,
    summary text not null
);
"""

# The order of sections on a bill, from the bill-sections fact.
SECTIONS = ("plan charges", "add-ons", "charges outside the plan", "fees", "credits and refunds")

TICKET_CATEGORIES = {
    # category: (service kind, priority when the customer is not vulnerable, summary)
    "no-connection": ("broadband", "p2", "No broadband connection after router restart"),
    "slow-broadband": ("broadband", "p3", "Wired speed below the guaranteed speed"),
    "weak-wifi": ("broadband", "p4", "Poor wifi upstairs, line test normal"),
    "no-mobile-signal": ("mobile", "p2", "No service after network refresh"),
    "mobile-data-not-working": ("mobile", "p3", "Mobile data fails, calls and texts work"),
    "roaming-not-working": ("mobile", "p3", "No service abroad with roaming switched on"),
    "cannot-send-texts": ("mobile", "p3", "Texts fail to send"),
    "billing-question": (None, "p4", "Customer asked for a charge to be explained"),
}
OUTAGE_CAUSES = {
    "broadband": (
        "Damaged fibre cable",
        "Power failure at the exchange",
        "Software fault on network equipment",
        "Flooded street cabinet",
    ),
    "mobile": (
        "Mast equipment fault",
        "Power failure at a mast",
        "Storm damage to a mast",
        "Software fault on network equipment",
    ),
}
# Promotions that are not taken at the point of ordering a new service, so the
# generator does not hand them out: one is for renewals and one needs both services.
NOT_AT_ORDER = frozenset({"loyalty-renewal", "bundle-saver"})


def add_months(day: dt.date, months: int) -> dt.date:
    month = day.month - 1 + months
    year, month = day.year + month // 12, month % 12 + 1
    return dt.date(year, month, min(day.day, 28))


def value_on(entity: Entity, field: str, day: dt.date) -> Any:
    """The value a field had on a given day, read back through the entity's changes."""
    later = sorted(
        (c for c in entity.changes if c.field == field and c.changed_on > day),
        key=lambda change: change.changed_on,
    )
    return later[0].previous_value if later else getattr(entity, field)


def postcode_districts(towns: list[CoverageArea]) -> dict[str, str]:
    """The invented postcode district of each town, such as XA4. No real one starts with X."""
    ordered = sorted(towns, key=lambda town: town.id)
    return {
        town.id: f"X{string.ascii_uppercase[i // 9]}{i % 9 + 1}" for i, town in enumerate(ordered)
    }


class Builder:
    def __init__(self, areas: list[Facts], seed: int) -> None:
        self.facts = {facts.area: facts for facts in areas}
        self.today = areas[0].as_of
        self.now = dt.datetime.combine(self.today, NOON)
        self.rng = random.Random(seed)
        self.fake = Faker("en_GB")
        self.fake.seed_instance(seed)

        mobile, broadband = self.facts["mobile"], self.facts["broadband"]
        self.plans = {plan.id: plan for plan in mobile.plans}
        self.broadband_plans = {plan.id: plan for plan in broadband.broadband_plans}
        self.add_ons = {add_on.id: add_on for add_on in mobile.add_ons}
        self.extras = {extra.id: extra for extra in broadband.extras}
        self.zones = mobile.roaming_zones
        self.call_rates = self.facts["international"].call_rates
        self.devices = self.facts["devices"].devices
        self.promotions = self.facts["promotions"].promotions
        self.priorities = {p.id: p for p in self.facts["tickets"].ticket_priorities}
        self.towns = sorted(self.facts["coverage"].coverage_areas, key=lambda town: town.id)
        self.districts = postcode_districts(self.towns)
        self.fees = {fee.id: fee for facts in areas for fee in facts.fees}
        self.params = {policy.id: policy.parameters for facts in areas for policy in facts.policies}
        self.rows: dict[str, list[tuple]] = {
            name: []
            for name in (
                "customers",
                "mobile_lines",
                "broadband_services",
                "subscriptions",
                "bills",
                "bill_items",
                "outages",
                "tickets",
            )
        }
        self.used_numbers: set[str] = set()
        self.used_references: set[str] = set()

    # Small helpers

    def number(self, policy_id: str, parameter: str) -> int:
        """A policy parameter that the generator does arithmetic with."""
        value = self.params[policy_id][parameter]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{policy_id}.{parameter} is not a number")
        return value

    def chance(self, probability: float) -> bool:
        return self.rng.random() < probability

    def postcode(self, town_id: str) -> str:
        letters = "".join(self.rng.choices("ABDEFGHJLNPQRSTUWXYZ", k=2))
        return f"{self.districts[town_id]} {self.rng.randint(1, 9)}{letters}"

    def phone_number(self) -> str:
        while True:
            number = f"06{self.rng.randint(0, 999_999_999):09d}"
            if number not in self.used_numbers:
                self.used_numbers.add(number)
                return f"{number[:5]} {number[5:]}"

    def promotion_for(self, plan_id: str, start: dt.date, first_service: bool) -> str | None:
        """The promotion with the largest saving that was open to this order, if taken up."""
        open_to_order = [
            p
            for p in self.promotions
            if plan_id in p.applies_to
            and p.starts_on <= start <= p.ends_on
            and (first_service or not p.new_customers_only)
            and p.id not in NOT_AT_ORDER
        ]
        if not open_to_order or not self.chance(0.6):
            return None
        best = max(
            open_to_order, key=lambda p: (p.monthly_discount_pence * p.discount_months, p.id)
        )
        return best.id

    # Customers and their services

    def customer(self, number: int) -> None:
        customer_id = f"C{number:06d}"
        town = self.rng.choices(self.towns, weights=[t.mobile_5g_percent + 10 for t in self.towns])[
            0
        ]
        joined = self.today - dt.timedelta(days=self.rng.randint(10, 6 * 365))
        name = self.fake.name()
        slug = "".join(ch for ch in name.lower().replace(" ", ".") if ch.isalpha() or ch == ".")
        birth = self.today - dt.timedelta(days=self.rng.randint(18 * 366, 90 * 365))
        pays_by = "direct_debit" if self.chance(0.85) else "card"
        paper_bill = self.chance(0.06)
        vulnerable = self.chance(0.03)
        postcode = self.postcode(town.id)
        self.rows["customers"].append(
            (
                customer_id,
                name,
                birth.isoformat(),
                f"{slug}.{number}@example.com",
                town.id,
                postcode,
                joined.isoformat(),
                min(joined.day, 28),
                pays_by,
                int(paper_bill),
                int(vulnerable),
                int(self.chance(0.4)),
            )
        )

        kind = self.rng.choices(("mobile", "broadband", "both"), weights=(70, 12, 18))[0]
        services: list[dict] = []
        if kind in ("mobile", "both"):
            for i in range(self.rng.choices((1, 2, 3, 4, 5), weights=(62, 22, 9, 5, 2))[0]):
                start = joined if not services else self.later_start(joined)
                services.append(self.mobile_line(customer_id, len(services) + 1, start, i == 0))
        if kind in ("broadband", "both"):
            start = joined if not services else self.later_start(joined)
            services.append(
                self.broadband_service(customer_id, town, postcode, start, not services)
            )

        unpaid_since = self.bills(customer_id, joined, pays_by, paper_bill, services)
        restrict_after = self.number("late-payment", "service_restricted_after_days")
        restricted = unpaid_since is not None and (self.today - unpaid_since).days >= restrict_after
        for service in services:
            if restricted and service["status"] == "active":
                service["status"] = "restricted"
            self.rows[service["table"]].append(service["row"](service["status"]))
        if self.chance(0.07):
            self.ticket(customer_id, bool(vulnerable), services)

    def later_start(self, joined: dt.date) -> dt.date:
        return joined + dt.timedelta(days=self.rng.randint(0, (self.today - joined).days - 5))

    def mobile_line(self, customer_id: str, n: int, start: dt.date, first: bool) -> dict:
        on_sale = [p for p in self.plans.values() if value_on(p, "open_to_new_customers", start)]
        plan = self.rng.choice(sorted(on_sale, key=lambda p: p.id))
        line_id = f"L{customer_id[1:]}-{n}"
        allowance = None if plan.data_gb == "unlimited" else float(plan.data_gb)
        if allowance is None:
            used = round(self.rng.uniform(1, 220), 1)
        elif self.chance(0.06):
            used = allowance
        else:
            used = round(self.rng.uniform(0, allowance), 1)
        device = self.rng.choice(self.devices).id if self.chance(0.35) else None
        subscriptions = []
        if self.chance(0.08):
            monthly = [
                a
                for a in self.add_ons.values()
                if a.billing == "monthly" and plan.id in a.eligible_plans
            ]
            subscriptions = [a.id for a in monthly[:1]]
            for add_on_id in subscriptions:
                self.rows["subscriptions"].append((line_id, "add-on", add_on_id, start.isoformat()))
        blocked = self.chance(0.004)
        values = (
            customer_id,
            self.phone_number(),
            plan.id,
            "plastic" if self.chance(0.7) else "esim",
            int(self.chance(0.3)),
            int(self.chance(0.05)),
            self.rng.choice((2000, 2000, 2000, 1000, 5000, 0)),
            used,
            device,
            self.promotion_for(plan.id, start, first),
            start.isoformat(),
            add_months(start, plan.contract_months).isoformat(),
        )
        return {
            "table": "mobile_lines",
            "ref": line_id,
            "kind": "mobile",
            "plan": plan,
            "plan_kind": "plan",
            "start": start,
            "promotion": values[9],
            "subscriptions": subscriptions,
            "status": "blocked" if blocked else "active",
            "row": lambda status: (line_id, *values[:3], status, *values[3:]),
        }

    def broadband_service(
        self, customer_id, town, postcode: str, start: dt.date, first: bool
    ) -> dict:
        fastest = self.broadband_plans[town.fastest_broadband_plan]
        available = [
            p
            for p in self.broadband_plans.values()
            if value_on(p, "open_to_new_customers", start)
            and p.download_mbps <= fastest.download_mbps
            and (town.full_fibre_available or p.technology == "part_fibre")
        ]
        plan = self.rng.choice(sorted(available, key=lambda p: p.id))
        service_id = f"B{customer_id[1:]}"
        # Most lines test near the headline speed. A few test below the guarantee.
        if self.chance(0.05):
            tested = int(plan.guaranteed_download_mbps * self.rng.uniform(0.3, 0.95))
        else:
            tested = int(plan.download_mbps * self.rng.uniform(0.8, 1.0))
        subscriptions = [
            extra.id
            for extra in sorted(self.extras.values(), key=lambda e: e.id)
            if plan.id in extra.available_with and self.chance(0.1)
        ]
        for extra_id in subscriptions:
            self.rows["subscriptions"].append((service_id, "extra", extra_id, start.isoformat()))
        promotion = self.promotion_for(plan.id, start, first)
        serial = f"CG{self.rng.randint(0, 10**10 - 1):010d}"
        return {
            "table": "broadband_services",
            "ref": service_id,
            "kind": "broadband",
            "plan": plan,
            "plan_kind": "broadband-plan",
            "start": start,
            "promotion": promotion,
            "subscriptions": subscriptions,
            "status": "active",
            "row": lambda status: (
                service_id,
                customer_id,
                plan.id,
                status,
                postcode,
                serial,
                max(tested, 1),
                promotion,
                start.isoformat(),
                add_months(start, plan.contract_months).isoformat(),
            ),
        }

    # Bills

    def bills(self, customer_id, joined, pays_by, paper_bill, services) -> dt.date | None:
        """Write the customer's recent bills. Returns the date of the oldest unpaid bill."""
        bill_day = min(joined.day, 28)
        latest = self.today.replace(day=bill_day)
        if latest > self.today:
            latest = add_months(latest, -1)
        dates = [add_months(latest, -i) for i in range(BILLS_PER_CUSTOMER)][::-1]
        grace = self.number("late-payment", "grace_days")
        previous_late = False
        oldest_unpaid: dt.date | None = None
        for bill_date in dates:
            if bill_date <= joined:
                continue
            bill_id = f"INV-{customer_id[1:]}-{bill_date:%Y%m}"
            items = self.bill_items(bill_date, pays_by, paper_bill, services, previous_late)
            total = sum(item[4] for item in items)
            due = bill_date + dt.timedelta(days=grace)

            roll = self.rng.random()
            paid_on: dt.date | None
            if roll < 0.01:
                status, paid_on = "disputed", None
            elif roll < 0.03:
                status, paid_on = "overdue", None
            elif roll < 0.08:
                paid_on = bill_date + dt.timedelta(days=self.rng.randint(grace + 1, 40))
                status = "paid"
            else:
                paid_on = (
                    due
                    if pays_by == "direct_debit"
                    else bill_date + dt.timedelta(days=self.rng.randint(0, grace))
                )
                status = "paid"
            if paid_on is not None and paid_on > self.today:
                status, paid_on = ("due" if due >= self.today else "overdue"), None
            if status == "overdue" and due >= self.today:
                status = "due"
            previous_late = status == "overdue" or (paid_on is not None and paid_on > due)
            if status == "overdue" and oldest_unpaid is None:
                oldest_unpaid = bill_date

            vat = round(
                total
                * self.number("vat", "vat_percent")
                / (100 + self.number("vat", "vat_percent"))
            )
            self.rows["bills"].append(
                (
                    bill_id,
                    customer_id,
                    bill_date.isoformat(),
                    due.isoformat(),
                    total,
                    vat,
                    status,
                    paid_on.isoformat() if paid_on else None,
                )
            )
            ordered = sorted(items, key=lambda item: SECTIONS.index(item[0]))
            for position, item in enumerate(ordered, start=1):
                self.rows["bill_items"].append((bill_id, position, *item))
        return oldest_unpaid

    def bill_items(self, bill_date, pays_by, paper_bill, services, previous_late) -> list[tuple]:
        """Rows of (section, service_ref, description, quantity, amount_pence, fact_id)."""
        items: list[tuple] = []
        previous_bill = add_months(bill_date, -1)
        days_in_month = self.number("first-bill", "part_month_days_in_month")
        for service in services:
            plan, ref, start = service["plan"], service["ref"], service["start"]
            if start > bill_date:
                continue
            price = value_on(plan, "monthly_price_pence", bill_date)
            fact = f"{service['plan_kind']}.{plan.id}.monthly_price_pence"
            items.append(("plan charges", ref, f"{plan.name}, month in advance", 1, price, fact))
            if start > previous_bill:
                days = (bill_date - start).days
                if days:
                    items.append(
                        (
                            "plan charges",
                            ref,
                            f"{plan.name}, {days} days from {start.isoformat()}",
                            days,
                            price * days // days_in_month,
                            fact,
                        )
                    )
                setup = getattr(plan, "setup_fee_pence", 0)
                if setup:
                    items.append(
                        (
                            "fees",
                            ref,
                            f"{plan.name} setup fee",
                            1,
                            setup,
                            f"broadband-plan.{plan.id}.setup_fee_pence",
                        )
                    )
            promotion = next((p for p in self.promotions if p.id == service["promotion"]), None)
            months_billed = (bill_date.year - start.year) * 12 + bill_date.month - start.month
            if promotion and months_billed < promotion.discount_months:
                items.append(
                    (
                        "credits and refunds",
                        ref,
                        f"{promotion.name} discount",
                        1,
                        -promotion.monthly_discount_pence,
                        f"promotion.{promotion.id}.monthly_discount_pence",
                    )
                )
            for product_id in service["subscriptions"]:
                if service["kind"] == "mobile":
                    add_on = self.add_ons[product_id]
                    row = (add_on.name, add_on.price_pence, f"add-on.{product_id}.price_pence")
                else:
                    extra = self.extras[product_id]
                    row = (
                        extra.name,
                        extra.monthly_price_pence,
                        f"extra.{product_id}.monthly_price_pence",
                    )
                items.append(("add-ons", ref, row[0], 1, row[1], row[2]))
            if service["kind"] == "mobile":
                items += self.mobile_usage_items(plan, ref)

        if paper_bill:
            items.append(self.fee_item("paper-bill"))
        if pays_by != "direct_debit":
            items.append(self.fee_item("non-direct-debit"))
        if previous_late:
            items.append(self.fee_item("late-payment"))
        if self.chance(0.01):
            items.append(self.fee_item("failed-payment"))
        return items

    def fee_item(self, fee_id: str) -> tuple:
        fee = self.fees[fee_id]
        return ("fees", None, fee.name, 1, fee.amount_pence, f"fee.{fee_id}.amount_pence")

    def mobile_usage_items(self, plan, ref: str) -> list[tuple]:
        items: list[tuple] = []
        if self.chance(0.05):
            one_off = [
                a
                for a in sorted(self.add_ons.values(), key=lambda a: a.id)
                if a.billing == "one_off" and plan.id in a.eligible_plans
            ]
            if one_off:
                add_on = self.rng.choice(one_off)
                items.append(
                    (
                        "add-ons",
                        ref,
                        add_on.name,
                        1,
                        add_on.price_pence,
                        f"add-on.{add_on.id}.price_pence",
                    )
                )
        if self.chance(0.07):
            rate = self.rng.choice(self.call_rates)
            if plan.id not in rate.included_in_plans:
                minutes = self.rng.randint(1, 45)
                country = self.rng.choice(rate.countries)
                items.append(
                    (
                        "charges outside the plan",
                        ref,
                        f"Calls to {country}, {minutes} minutes",
                        minutes,
                        minutes * rate.pence_per_minute,
                        f"call-rate.{rate.id}.pence_per_minute",
                    )
                )
        if self.chance(0.04):
            zone = self.rng.choice(self.zones)
            if zone.id not in plan.included_roaming_zones:
                days = self.rng.randint(1, 10)
                country = self.rng.choice(zone.countries)
                items.append(
                    (
                        "charges outside the plan",
                        ref,
                        f"Roaming in {country}, {days} days",
                        days,
                        days * zone.daily_rate_pence,
                        f"roaming-zone.{zone.id}.daily_rate_pence",
                    )
                )
        return items

    # Outages and tickets

    def outages(self) -> None:
        towns = self.rng.sample(self.towns, 14)
        notice = self.number("planned-work", "notice_days")
        for i, town in enumerate(towns):
            service = "broadband" if i % 2 == 0 else "mobile"
            resolved: dt.datetime | None = None
            expected: dt.datetime | None = None
            cause: str | None = self.rng.choice(OUTAGE_CAUSES[service])
            if i < 4:  # happening now
                started = self.now - dt.timedelta(hours=self.rng.randint(1, 60))
                expected = self.now + dt.timedelta(hours=self.rng.randint(2, 30))
                if i == 3:  # nothing known yet
                    expected, cause = None, None
                planned = False
            elif i < 10:  # over
                started = self.now - dt.timedelta(
                    days=self.rng.randint(2, 30), hours=self.rng.randint(0, 23)
                )
                resolved = started + dt.timedelta(hours=self.rng.randint(1, 90))
                planned = False
            else:  # planned work, in the night window
                day = self.today + dt.timedelta(days=self.rng.randint(notice, notice + 14))
                opens = self.number("planned-work", "window_start_hour")
                closes = self.number("planned-work", "window_end_hour")
                started = dt.datetime.combine(day, dt.time(opens))
                expected = dt.datetime.combine(day, dt.time(closes))
                cause, planned = "Planned work", True
            self.rows["outages"].append(
                (
                    f"OUT-{i + 1:04d}",
                    service,
                    town.id,
                    self.districts[town.id],
                    int(planned),
                    started.isoformat(timespec="minutes"),
                    expected.isoformat(timespec="minutes") if expected else None,
                    resolved.isoformat(timespec="minutes") if resolved else None,
                    cause,
                )
            )

    def ticket(self, customer_id: str, vulnerable: bool, services: list[dict]) -> None:
        kinds = {service["kind"] for service in services}
        options = sorted(
            c for c, (kind, _, _) in TICKET_CATEGORIES.items() if kind is None or kind in kinds
        )
        category = self.rng.choice(options)
        kind, priority, summary = TICKET_CATEGORIES[category]
        if vulnerable and priority == "p2":
            priority = "p1"
        service_ref = next((s["ref"] for s in services if s["kind"] == kind), None)
        target = self.priorities[priority]
        opened = self.now - dt.timedelta(hours=self.rng.randint(1, 30 * 24))
        age_hours = (self.now - opened).total_seconds() / 3600
        resolved_at: dt.datetime | None = None
        if age_hours > target.resolution_hours * 1.5 or self.chance(0.5):
            took = self.rng.uniform(0.2, 1.3) * target.resolution_hours
            if took < age_hours:
                resolved_at = opened + dt.timedelta(hours=took)
        closed_after = self.number("ticket-closure", "closed_after_days_without_reply")
        if resolved_at is None:
            status = "open" if age_hours < target.first_response_hours else "in_progress"
        elif (self.now - resolved_at).days >= closed_after:
            status = "closed"
        else:
            status = "resolved"
        while True:
            reference = "".join(self.rng.choices(string.ascii_uppercase, k=2)) + (
                f"{self.rng.randint(0, 999_999):06d}"
            )
            if reference not in self.used_references:
                self.used_references.add(reference)
                break
        self.rows["tickets"].append(
            (
                reference,
                customer_id,
                service_ref,
                category,
                priority,
                status,
                opened.isoformat(timespec="minutes"),
                (opened + dt.timedelta(hours=target.first_response_hours)).isoformat(
                    timespec="minutes"
                ),
                (opened + dt.timedelta(hours=target.resolution_hours)).isoformat(
                    timespec="minutes"
                ),
                resolved_at.isoformat(timespec="minutes") if resolved_at else None,
                summary,
            )
        )


def content_hash(rows: dict[str, list[tuple]]) -> str:
    digest = hashlib.sha256()
    for table in sorted(rows):
        for row in rows[table]:
            digest.update(json.dumps([table, *row], ensure_ascii=False).encode())
    return digest.hexdigest()


def facts_hash(facts_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(facts_dir.glob("*.yaml")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def describe(builder: Builder, facts_dir: Path, seed: int) -> dict:
    """What was built: the seed, the facts and a hash of every row, and the row counts."""
    return {
        "seed": seed,
        "as_of": builder.today.isoformat(),
        "facts_sha256": facts_hash(facts_dir),
        "content_sha256": content_hash(builder.rows),
        "rows": {table: len(rows) for table, rows in builder.rows.items()},
    }


def generate(
    facts_dir: Path, customers: int = DEFAULT_CUSTOMERS, seed: int = DEFAULT_SEED
) -> Builder:
    """Every row of the mock world, in `builder.rows`, in the column order of `SCHEMA`.

    The SQLite file (`build`) and the PostgreSQL seed (`seed`) are both written from this,
    so the two hold the same customers with the same ids and values.
    """
    builder = Builder(load_all(facts_dir), seed)
    builder.outages()
    for number in range(1, customers + 1):
        builder.customer(number)
    return builder


def build(
    facts_dir: Path, out_dir: Path, customers: int = DEFAULT_CUSTOMERS, seed: int = DEFAULT_SEED
) -> dict:
    """Write customers.sqlite and manifest.json into out_dir, and return the manifest."""
    builder = generate(facts_dir, customers, seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    database = out_dir / "customers.sqlite"
    database.unlink(missing_ok=True)
    connection = sqlite3.connect(database)
    connection.executescript(SCHEMA)
    for table, rows in builder.rows.items():
        if rows:
            marks = ", ".join("?" * len(rows[0]))
            connection.executemany(f"insert into {table} values ({marks})", rows)
    connection.commit()
    connection.close()

    manifest = describe(builder, facts_dir, seed)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--out", type=data_path, default="data/mock")
    parser.add_argument("--customers", type=int, default=DEFAULT_CUSTOMERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    print(json.dumps(build(args.facts, args.out, args.customers, args.seed), indent=2))


if __name__ == "__main__":
    main()
