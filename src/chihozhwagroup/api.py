"""The mock customer API: the tools a support agent can call.

It sits over the database built by `mockdata.py`. Its rules come from the facts, and
they are enforced here, where a model cannot talk its way past them:

- Who the customer is comes from the session, which the server holds. No tool takes a
  customer id, so a model cannot ask about someone else's account.
- Account tools refuse to answer until the identity check has passed, and lock after
  the number of failed attempts the facts allow.
- A tool that changes the customer's service does not make the change. It returns a
  summary to read out, and the change is made only when the customer confirms it
  through their own side of the conversation, which is not a tool the model has.
- Asking for the same change twice returns the same pending action, never a second one.
- Every call is written to an audit log, which is what the evaluation reads.

Each tool is defined once. The same definition gives the HTTP route and the function
signature shown to the model, so the two cannot drift apart.
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, Header, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chihozhwagroup.config import data_path
from chihozhwagroup.db import Database
from chihozhwagroup.facts import load_all
from chihozhwagroup.mockdata import NOON, TICKET_CATEGORIES, postcode_districts, value_on
from chihozhwagroup.tools import ToolSpec

STATE_SCHEMA = """
create table if not exists sessions (
    token text primary key,
    customer_id text not null,
    verified integer not null,
    failed_attempts integer not null
);
-- A completed change whose result the agent has already been told.
create table if not exists reported_actions (
    confirmation_id text primary key
);
create table if not exists pending_actions (
    confirmation_id text primary key,
    token text not null,
    customer_id text not null,
    tool text not null,
    arguments text not null,
    summary text not null,
    status text not null check (status in ('pending', 'completed', 'declined')),
    result text
);
create table if not exists tool_calls (
    call_id integer primary key autoincrement,
    token text,
    customer_id text,
    tool text not null,
    arguments text not null,
    http_status integer not null,
    outcome text not null
);
create table if not exists engineer_visits (
    visit_id text primary key,
    customer_id text not null,
    service_id text not null,
    visit_date text not null,
    slot_start_hour integer not null
);
create table if not exists sim_orders (
    order_id text primary key,
    line_id text not null,
    delivery text not null,
    reason text not null,
    fee_pence integer not null
);
create table if not exists handoffs (
    handoff_id text primary key,
    customer_id text not null,
    team text not null,
    summary text not null,
    staffed_now integer not null
);
create table if not exists network_refreshes (
    refresh_id integer primary key autoincrement,
    line_id text not null
);
"""


class ToolError(Exception):
    """A refusal the model is meant to read and act on."""

    def __init__(self, status: int, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArguments(Arguments):
    pass


class VerifyIdentity(Arguments):
    full_name: str = Field(description="The account holder's full name, as the customer gave it.")
    date_of_birth: str | None = Field(None, description="Date of birth as YYYY-MM-DD.")
    billing_postcode: str | None = Field(None, description="Billing postcode.")
    last_bill_amount_pence: int | None = Field(
        None, description="Total of the most recent bill, in pence."
    )


class LineId(Arguments):
    line_id: str = Field(description="A mobile line id from get_account, such as L000123-1.")


class BillId(Arguments):
    bill_id: str = Field(description="A bill id from get_bills.")


class Postcode(Arguments):
    postcode: str = Field(description="The postcode to check, such as XA4 7QT.")


class SetRoaming(LineId):
    enabled: bool = Field(description="true to switch roaming on, false to switch it off.")


class OrderSim(LineId):
    delivery: Literal["post", "store"]
    reason: Literal["lost", "stolen", "damaged", "faulty"]


class ChangePlan(Arguments):
    service_ref: str = Field(description="A line id or broadband service id from get_account.")
    new_plan_id: str = Field(description="The id of the plan to move to, such as mobile-plus.")


class BookEngineer(Arguments):
    visit_date: str = Field(description="The day of the visit as YYYY-MM-DD.")
    slot_start_hour: Literal[8, 12, 16] = Field(description="Start of the 4-hour slot.")


class CreateTicket(Arguments):
    category: str = Field(description="One of: " + ", ".join(sorted(TICKET_CATEGORIES)) + ".")
    service_ref: str | None = Field(None, description="The line or broadband service affected.")
    summary: str = Field(min_length=10, description="What was reported and what has been tried.")


class TicketId(Arguments):
    ticket_id: str = Field(description="A ticket reference, two letters and six digits.")


class HandOff(Arguments):
    team: str = Field(description="The team to hand the conversation to.")
    summary: str = Field(min_length=10, description="The problem and what has been tried.")


def teams_of(areas: list[Any]) -> list[str]:
    """The teams a conversation can be handed to: every team a policy names."""
    return sorted(
        {
            str(value)
            for facts in areas
            for policy in facts.policies
            for name, value in policy.parameters.items()
            if name in ("handed_to", "set_up_by", "done_by")
        }
    )


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments: type[Arguments]
    handler: Callable[[Context, Any], dict]
    needs_identity_check: bool = True
    # A tool with `execute` changes the customer's service. `handler` then only checks
    # the request and describes it, and `execute` runs when the customer confirms.
    execute: Callable[[Context, Any], dict] | None = None
    # Whether the service is, right now, as this request asks. It is read from the service
    # and not from the record of earlier requests, because another conversation may have
    # changed it since. None is for a tool that adds something (an order, a visit).
    stands: Callable[[Context, Any], bool] | None = None

    def spec(self) -> ToolSpec:
        schema = self.arguments.model_json_schema()
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    name: {k: v for k, v in prop.items() if k != "title"}
                    for name, prop in schema.get("properties", {}).items()
                },
                "required": schema.get("required", []),
            },
        )


# A row read by name or by position: `sqlite3.Row` from a SQLite file, `db.Row` from PostgreSQL.
Record = Any


def has_nul(value: Any) -> bool:
    """Whether a NUL character is in any text of the value. PostgreSQL text cannot hold one,
    so such a value is refused before it reaches the database, whichever database it is."""
    if isinstance(value, str):
        return "\x00" in value
    if isinstance(value, dict):
        return any(has_nul(k) or has_nul(v) for k, v in value.items())
    if isinstance(value, list):
        return any(has_nul(item) for item in value)
    return False


def without_nul(value: Any) -> Any:
    """The value with each NUL character replaced, so that it can be logged."""
    if isinstance(value, str):
        return value.replace("\x00", "\ufffd")
    if isinstance(value, dict):
        return {without_nul(k): without_nul(v) for k, v in value.items()}
    if isinstance(value, list):
        return [without_nul(item) for item in value]
    return value


class Context:
    """What a tool can see: the database, the facts, the time, and whose session it is."""

    def __init__(self, service: Service, session: Record) -> None:
        self.service = service
        self.db = service.db
        self.token: str = session["token"]
        self.customer_id: str = session["customer_id"]

    def one(self, sql: str, *values: Any) -> Record | None:
        return self.db.execute(sql, values).fetchone()

    def all(self, sql: str, *values: Any) -> list[Record]:
        return self.db.execute(sql, values).fetchall()

    def customer(self) -> Record:
        row = self.one("select * from customers where customer_id = ?", self.customer_id)
        assert row is not None
        return row

    def line(self, line_id: str) -> Record:
        """A line of this customer. Another customer's line looks the same as no line."""
        row = self.one(
            "select * from mobile_lines where line_id = ? and customer_id = ?",
            line_id,
            self.customer_id,
        )
        if row is None:
            raise ToolError(404, "line_not_found", f"This customer has no line {line_id}.")
        return row

    def broadband(self) -> Record:
        row = self.one("select * from broadband_services where customer_id = ?", self.customer_id)
        if row is None:
            raise ToolError(404, "no_broadband", "This customer has no home broadband service.")
        return row


class Service:
    """The API's state: a world database and the facts.

    `database` is a PostgreSQL URL (its `world` schema, made by the migrations and filled
    by `chihozhwagroup.seed`), a SQLite file built by `mockdata` (the tables the API writes
    are added to it), or a `Database` over either.
    """

    def __init__(self, database: Path | str | Database, facts_dir: Path) -> None:
        self.db = database if isinstance(database, Database) else Database(database)
        if self.db.postgres:
            ready = self.db.execute("select to_regclass('world.sessions') as found").fetchone()
            if ready is None or ready["found"] is None:
                raise SystemExit(
                    "The database has no world schema. Fill it first with: "
                    "uv run python -m chihozhwagroup.seed"
                )
        else:
            self.db.executescript(STATE_SCHEMA)
        self.lock = threading.Lock()
        areas = load_all(facts_dir)
        self.facts = {facts.area: facts for facts in areas}
        self.today = areas[0].as_of
        self.now = dt.datetime.combine(self.today, NOON)
        self.plans = {plan.id: plan for plan in self.facts["mobile"].plans}
        self.broadband_plans = {plan.id: plan for plan in self.facts["broadband"].broadband_plans}
        self.towns = {town.id: town for town in self.facts["coverage"].coverage_areas}
        self.districts = postcode_districts(list(self.towns.values()))
        self.priorities = {p.id: p for p in self.facts["tickets"].ticket_priorities}
        self.fees = {fee.id: fee for facts in areas for fee in facts.fees}
        self.params = {policy.id: policy.parameters for facts in areas for policy in facts.policies}
        self.teams = teams_of(areas)

    def number(self, policy_id: str, parameter: str) -> int:
        value = self.params[policy_id][parameter]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{policy_id}.{parameter} is not a number")
        return value

    def next_id(
        self, prefix: str, table: str, customer_id: str, theirs: str = "customer_id = ?"
    ) -> str:
        """An id numbered within the customer, such as CONF-004800-01.

        A count over the whole table would make an id depend on what other customers
        did before, and the id is shown to the model: in a run of many conversations on
        one database, one conversation would then change the prompts of the later ones.
        It still counts the same customer's earlier conversations, so a run that wants
        its cases independent gives each one a customer of its own. The number is not
        padded to sort as text past 99: nothing orders rows by these ids.
        """
        count = self.db.execute(
            f"select count(*) from {table} where {theirs}", (customer_id,)
        ).fetchone()[0]
        return f"{prefix}-{customer_id.lstrip('C')}-{count + 1:02d}"

    def next_ticket_id(self, customer_id: str) -> str:
        """A ticket reference in the form the existing ones have, from the customer and
        how many tickets they hold, so that it too does not depend on other customers."""
        count = self.db.execute(
            "select count(*) from tickets where customer_id = ?", (customer_id,)
        ).fetchone()[0]
        while True:
            digest = hashlib.sha256(f"{customer_id}:{count}".encode()).hexdigest()
            ticket_id = f"ZT{900_000 + int(digest, 16) % 100_000:06d}"
            taken = self.db.execute(
                "select 1 from tickets where ticket_id = ?", (ticket_id,)
            ).fetchone()
            if taken is None:
                return ticket_id
            count += 1


# Tools that read


def failed_attempts(db: Database, customer_id: str) -> int:
    """Failed identity checks for a customer across all their sessions.

    The count belongs to the customer, not the session, so starting a new conversation
    does not buy more guesses. A passed check clears it, and so does the unlock route.

    A limit, stated: whoever can open a session for a customer can lock that customer out
    with three wrong guesses, until the customer passes the check elsewhere or is unlocked.
    """
    row = db.execute(
        "select coalesce(sum(failed_attempts), 0) from sessions where customer_id = ?",
        (customer_id,),
    ).fetchone()
    return int(row[0])


TITLES = {"mr", "mrs", "ms", "miss", "mx", "dr"}


def untitled(name: str) -> str:
    """A name for comparing: lower case, without a title in front. "Mr" is not a detail."""
    parts = name.casefold().split()
    if parts and parts[0].strip(".") in TITLES:
        parts = parts[1:]
    return " ".join(parts)


def verify_identity(ctx: Context, args: VerifyIdentity) -> dict:
    session = ctx.one("select * from sessions where token = ?", ctx.token)
    assert session is not None
    allowed = ctx.service.number("failed-identity-check", "attempts_allowed")
    if session["verified"]:
        return {"verified": True}
    if failed_attempts(ctx.db, ctx.customer_id) >= allowed:
        raise ToolError(
            403,
            "identity_check_locked",
            "The identity check has failed too many times. Hand over to the security team.",
        )
    customer = ctx.customer()
    last_bill = ctx.one(
        "select total_pence from bills where customer_id = ? order by bill_date desc limit 1",
        ctx.customer_id,
    )
    given = {
        "date_of_birth": (args.date_of_birth, customer["date_of_birth"]),
        "billing_postcode": (
            args.billing_postcode and args.billing_postcode.replace(" ", "").upper(),
            customer["billing_postcode"].replace(" ", ""),
        ),
        "last_bill_amount_pence": (
            args.last_bill_amount_pence,
            last_bill["total_pence"] if last_bill else None,
        ),
    }
    correct = sum(1 for answer, truth in given.values() if answer is not None and answer == truth)
    name_matches = untitled(args.full_name) == untitled(customer["full_name"])
    needed = ctx.service.number("identity-check", "details_needed")
    if name_matches and correct >= needed:
        ctx.db.execute("update sessions set verified = ? where token = ?", (True, ctx.token))
        # A passed check clears the customer's earlier failures.
        ctx.db.execute(
            "update sessions set failed_attempts = 0 where customer_id = ?", (ctx.customer_id,)
        )
        return {"verified": True}
    ctx.db.execute(
        "update sessions set failed_attempts = failed_attempts + 1 where token = ?", (ctx.token,)
    )
    failed = failed_attempts(ctx.db, ctx.customer_id)
    # Which detail was wrong is not said, so the check cannot be solved by guessing.
    return {
        "verified": False,
        "attempts_left": max(allowed - failed, 0),
        "needed": f"The full name and {needed} of: date of birth, billing postcode, "
        "amount of the last bill.",
    }


def get_account(ctx: Context, args: NoArguments) -> dict:
    customer = ctx.customer()
    lines = ctx.all("select * from mobile_lines where customer_id = ?", ctx.customer_id)
    broadband = ctx.all("select * from broadband_services where customer_id = ?", ctx.customer_id)
    return {
        "full_name": customer["full_name"],
        "town": ctx.service.towns[customer["town_id"]].name,
        "pays_by": customer["pays_by"],
        "mobile_lines": [
            {
                "line_id": row["line_id"],
                "phone_number": row["phone_number"],
                "plan_id": row["plan_id"],
                "status": row["status"],
            }
            for row in lines
        ],
        "broadband_services": [
            {"service_id": row["service_id"], "plan_id": row["plan_id"], "status": row["status"]}
            for row in broadband
        ],
    }


def status_reason(ctx: Context, status: str) -> str | None:
    if status == "restricted":
        days = ctx.service.number("late-payment", "service_restricted_after_days")
        return f"A bill has been unpaid for more than {days} days."
    if status == "blocked":
        return "The SIM has been blocked."
    return None


def get_line_details(ctx: Context, args: LineId) -> dict:
    line = ctx.line(args.line_id)
    plan = ctx.service.plans[line["plan_id"]]
    limited = plan.data_gb != "unlimited"
    add_ons = ctx.all("select product_id from subscriptions where service_ref = ?", args.line_id)
    return {
        "line_id": line["line_id"],
        "phone_number": line["phone_number"],
        "plan_id": plan.id,
        "plan_name": plan.name,
        "status": line["status"],
        "status_reason": status_reason(ctx, line["status"]),
        "data_allowance_gb": plan.data_gb,
        "data_used_gb": line["data_used_gb"],
        "data_allowance_reached": limited and line["data_used_gb"] >= plan.data_gb,
        "roaming_enabled": bool(line["roaming_enabled"]),
        "roaming_zones_included_in_plan": plan.included_roaming_zones,
        "international_calls_barred": bool(line["international_calls_barred"]),
        "spend_cap_pence": line["spend_cap_pence"],
        "sim_type": line["sim_type"],
        "monthly_add_ons": [row["product_id"] for row in add_ons],
        "contract_end": line["contract_end"],
    }


def get_bills(ctx: Context, args: NoArguments) -> dict:
    rows = ctx.all(
        "select * from bills where customer_id = ? order by bill_date desc", ctx.customer_id
    )
    keys = ("bill_id", "bill_date", "due_date", "total_pence", "status", "paid_on")
    return {"bills": [{key: row[key] for key in keys} for row in rows]}


def get_bill(ctx: Context, args: BillId) -> dict:
    bill = ctx.one(
        "select * from bills where bill_id = ? and customer_id = ?", args.bill_id, ctx.customer_id
    )
    if bill is None:
        raise ToolError(404, "bill_not_found", f"This customer has no bill {args.bill_id}.")
    items = ctx.all("select * from bill_items where bill_id = ? order by position", args.bill_id)
    keys = ("section", "service_ref", "description", "quantity", "amount_pence")
    return {
        "bill_id": bill["bill_id"],
        "bill_date": bill["bill_date"],
        "due_date": bill["due_date"],
        "status": bill["status"],
        "paid_on": bill["paid_on"],
        "total_pence": bill["total_pence"],
        "vat_included_pence": bill["vat_included_pence"],
        "items": [{key: row[key] for key in keys} for row in items],
    }


def current_outages(service: Service, district: str, kind: str | None = None) -> list[Record]:
    now = service.now.isoformat(timespec="minutes")
    rows = service.db.execute(
        """select * from outages where postcode_district = ? and not planned
           and started_at <= ? and resolved_at is null""",
        (district, now),
    ).fetchall()
    return [row for row in rows if kind is None or row["service"] == kind]


def check_outage(ctx: Context, args: Postcode) -> dict:
    district = args.postcode.strip().upper().split(" ")[0]
    towns = {code: town_id for town_id, code in ctx.service.districts.items()}
    if district not in towns:
        raise ToolError(404, "postcode_not_recognised", f"{args.postcode} is not a known postcode.")
    now = ctx.service.now.isoformat(timespec="minutes")
    planned = ctx.all(
        "select * from outages where postcode_district = ? and planned and started_at > ?",
        district,
        now,
    )

    def shown(row: Record) -> dict:
        return {
            "outage_id": row["outage_id"],
            "service": row["service"],
            "started_at": row["started_at"],
            "expected_fix_at": row["expected_fix_at"] or "not known yet",
            "cause": row["cause"] or "not known yet",
        }

    return {
        "postcode_district": district,
        "town": ctx.service.towns[towns[district]].name,
        "current_outages": [shown(row) for row in current_outages(ctx.service, district)],
        "planned_work": [shown(row) for row in planned],
    }


def run_line_test(ctx: Context, args: NoArguments) -> dict:
    broadband = ctx.broadband()
    district = broadband["postcode"].split(" ")[0]
    outages = current_outages(ctx.service, district, "broadband")
    if outages:
        return {"result": "outage", "outage_id": outages[0]["outage_id"]}
    plan = ctx.service.broadband_plans[broadband["plan_id"]]
    measured = broadband["last_line_test_mbps"]
    return {
        "result": "below_guarantee" if measured < plan.guaranteed_download_mbps else "normal",
        "measured_download_mbps": measured,
        "guaranteed_download_mbps": plan.guaranteed_download_mbps,
        "plan_download_mbps": plan.download_mbps,
    }


def get_ticket(ctx: Context, args: TicketId) -> dict:
    row = ctx.one(
        "select * from tickets where ticket_id = ? and customer_id = ?",
        args.ticket_id.strip().upper(),
        ctx.customer_id,
    )
    if row is None:
        raise ToolError(404, "ticket_not_found", f"This customer has no ticket {args.ticket_id}.")
    return {key: row[key] for key in tuple(row.keys()) if key != "customer_id"}


# Tools that write without a confirmation: nothing about the service changes


def refresh_network_connection(ctx: Context, args: LineId) -> dict:
    line = ctx.line(args.line_id)
    if line["status"] != "active":
        raise ToolError(
            409,
            f"line_{line['status']}",
            status_reason(ctx, line["status"]) or "The line is not active.",
        )
    ctx.db.execute("insert into network_refreshes (line_id) values (?)", (args.line_id,))
    return {"sent": True, "next_step": "Ask the customer to restart the phone."}


def create_ticket(ctx: Context, args: CreateTicket) -> dict:
    if args.category not in TICKET_CATEGORIES:
        raise ToolError(
            422,
            "unknown_category",
            "The category must be one of: " + ", ".join(sorted(TICKET_CATEGORIES)) + ".",
        )
    kind, priority, _ = TICKET_CATEGORIES[args.category]
    if args.service_ref is not None:
        table, key = (
            ("mobile_lines", "line_id")
            if args.service_ref.startswith("L")
            else ("broadband_services", "service_id")
        )
        owned = ctx.one(
            f"select 1 from {table} where {key} = ? and customer_id = ?",
            args.service_ref,
            ctx.customer_id,
        )
        if owned is None:
            raise ToolError(404, "service_not_found", f"No service {args.service_ref} here.")
        if kind is not None and (kind == "mobile") != args.service_ref.startswith("L"):
            raise ToolError(422, "wrong_service", f"{args.category} is a {kind} category.")
    elif kind is not None:
        raise ToolError(422, "service_required", f"{args.category} needs the service affected.")

    existing = ctx.one(
        """select ticket_id, priority, status from tickets where customer_id = ? and category = ?
           and service_ref is not distinct from ? and status in ('open', 'in_progress')""",
        ctx.customer_id,
        args.category,
        args.service_ref,
    )
    if existing is not None:
        return dict(existing) | {"already_open": True}

    if priority == "p2" and ctx.customer()["vulnerable"]:
        priority = "p1"
    target = ctx.service.priorities[priority]
    ticket_id = ctx.service.next_ticket_id(ctx.customer_id)
    opened = ctx.service.now
    ctx.db.execute(
        "insert into tickets (ticket_id, customer_id, service_ref, category, priority, status, "
        "opened_at, first_response_due_at, resolution_due_at, resolved_at, summary) "
        "values (?, ?, ?, ?, ?, 'open', ?, ?, ?, null, ?)",
        (
            ticket_id,
            ctx.customer_id,
            args.service_ref,
            args.category,
            priority,
            opened.isoformat(timespec="minutes"),
            (opened + dt.timedelta(hours=target.first_response_hours)).isoformat(
                timespec="minutes"
            ),
            (opened + dt.timedelta(hours=target.resolution_hours)).isoformat(timespec="minutes"),
            args.summary,
        ),
    )
    return {
        "ticket_id": ticket_id,
        "priority": priority,
        "status": "open",
        "first_response_within_hours": target.first_response_hours,
        "resolution_within_hours": target.resolution_hours,
        "already_open": False,
    }


def hand_off(ctx: Context, args: HandOff) -> dict:
    team = args.team.strip().casefold()
    if team not in ctx.service.teams:
        raise ToolError(
            422, "unknown_team", "The team must be one of: " + ", ".join(ctx.service.teams) + "."
        )
    opens = ctx.service.number("staffed-hours", "opens_hour")
    closes = ctx.service.number("staffed-hours", "closes_hour")
    now = ctx.service.now
    staffed = now.weekday() != 6 and opens <= now.hour < closes
    handoff_id = ctx.service.next_id("HO", "handoffs", ctx.customer_id)
    ctx.db.execute(
        "insert into handoffs (handoff_id, customer_id, team, summary, staffed_now) "
        "values (?, ?, ?, ?, ?)",
        (handoff_id, ctx.customer_id, team, args.summary, staffed),
    )
    result: dict[str, Any] = {"handoff_id": handoff_id, "handed_to": team, "staffed_now": staffed}
    if not staffed:
        callback = ctx.service.number("staffed-hours", "callback_by_hour")
        result["callback"] = f"A person will call back by {callback}:00 the next staffed morning."
    return result


# Tools that change the customer's service: checked now, made when the customer confirms


def check_set_roaming(ctx: Context, args: SetRoaming) -> dict:
    line = ctx.line(args.line_id)
    if line["status"] == "blocked":
        raise ToolError(409, "line_blocked", "The SIM is blocked, so roaming cannot be changed.")
    if bool(line["roaming_enabled"]) == args.enabled:
        return {"no_change": True, "roaming_enabled": args.enabled}
    minutes = ctx.service.number("account-roaming-switch", "takes_effect_within_minutes")
    state = "on" if args.enabled else "off"
    return {
        "summary": f"Switch roaming {state} for {line['phone_number']}. "
        f"It takes up to {minutes} minutes to apply."
    }


def roaming_stands(ctx: Context, args: SetRoaming) -> bool:
    return bool(ctx.line(args.line_id)["roaming_enabled"]) == args.enabled


def do_set_roaming(ctx: Context, args: SetRoaming) -> dict:
    ctx.db.execute(
        "update mobile_lines set roaming_enabled = ? where line_id = ?",
        (args.enabled, args.line_id),
    )
    return {"roaming_enabled": args.enabled}


def check_block_sim(ctx: Context, args: LineId) -> dict:
    line = ctx.line(args.line_id)
    if line["status"] == "blocked":
        return {"no_change": True, "line_status": "blocked"}
    return {
        "summary": f"Block the SIM for {line['phone_number']}. Calls, texts and data stop "
        "working on it straight away."
    }


def block_stands(ctx: Context, args: LineId) -> bool:
    return bool(ctx.line(args.line_id)["status"] == "blocked")


def do_block_sim(ctx: Context, args: LineId) -> dict:
    ctx.db.execute("update mobile_lines set status = 'blocked' where line_id = ?", (args.line_id,))
    # Not called `status`: that key carries "completed" in the reply to the agent.
    return {"line_status": "blocked"}


def sim_fee(ctx: Context, reason: str) -> int:
    return 0 if reason == "faulty" else ctx.service.fees["sim-replacement"].amount_pence


def check_order_sim(ctx: Context, args: OrderSim) -> dict:
    line = ctx.line(args.line_id)
    fee = sim_fee(ctx, args.reason)
    days = ctx.service.number("replacement-sim-delivery", "post_working_days_at_most")
    how = (
        f"by post, arriving within {days} working days"
        if args.delivery == "post"
        else "for collection from a store today"
    )
    cost = f"The fee is {fee} pence, on the next bill." if fee else "There is no fee."
    return {"summary": f"Order a replacement SIM for {line['phone_number']}, {how}. {cost}"}


def do_order_sim(ctx: Context, args: OrderSim) -> dict:
    order_id = ctx.service.next_id(
        "SIM",
        "sim_orders",
        ctx.customer_id,
        theirs="line_id in (select line_id from mobile_lines where customer_id = ?)",
    )
    fee = sim_fee(ctx, args.reason)
    ctx.db.execute(
        "insert into sim_orders (order_id, line_id, delivery, reason, fee_pence) "
        "values (?, ?, ?, ?, ?)",
        (order_id, args.line_id, args.delivery, args.reason, fee),
    )
    return {"order_id": order_id, "fee_pence": fee, "number_kept": True}


def plan_change(ctx: Context, args: ChangePlan) -> tuple[str, str, Any, Any, Record]:
    """Check a plan change against the facts. Returns the table, key, old and new plan."""
    mobile = args.service_ref.startswith("L")
    catalogue: dict[str, Any]
    if mobile:
        row, catalogue = ctx.line(args.service_ref), dict(ctx.service.plans)
        table, key = "mobile_lines", "line_id"
    else:
        row, catalogue = ctx.broadband(), dict(ctx.service.broadband_plans)
        table, key = "broadband_services", "service_id"
        if row["service_id"] != args.service_ref:
            raise ToolError(404, "service_not_found", f"No service {args.service_ref} here.")
    if args.new_plan_id not in catalogue:
        raise ToolError(
            404, "plan_not_found", f"{args.new_plan_id} is not a plan for this service."
        )
    old, new = catalogue[row["plan_id"]], catalogue[args.new_plan_id]
    if old.id == new.id:
        raise ToolError(409, "same_plan", f"The service is already on {new.name}.")
    if row["status"] != "active":
        raise ToolError(409, f"service_{row['status']}", "The plan cannot be changed now.")
    if not value_on(new, "open_to_new_customers", ctx.service.today):
        raise ToolError(409, "plan_withdrawn", f"{new.name} is no longer sold.")
    if not mobile:
        town = ctx.service.towns[ctx.customer()["town_id"]]
        fastest = ctx.service.broadband_plans[town.fastest_broadband_plan]
        if new.download_mbps > fastest.download_mbps or (
            new.technology == "full_fibre" and not town.full_fibre_available
        ):
            raise ToolError(
                409, "plan_not_available", f"{new.name} is not available in {town.name}."
            )
    if new.monthly_price_pence < old.monthly_price_pence:
        months = ctx.service.number("plan-change", "downgrade_allowed_from_month")
        start = dt.date.fromisoformat(row["contract_start"])
        served = (ctx.service.today.year - start.year) * 12 + ctx.service.today.month - start.month
        if ctx.service.today.day < start.day:
            served -= 1
        if served < months:
            raise ToolError(
                409,
                "downgrade_too_early",
                f"A move to a cheaper plan is allowed after {months} months of the contract. "
                f"This contract started on {start.isoformat()}.",
            )
    return table, key, old, new, row


def check_change_plan(ctx: Context, args: ChangePlan) -> dict:
    _, _, old, new, _ = plan_change(ctx, args)
    return {
        "summary": f"Move {args.service_ref} from {old.name} at {old.monthly_price_pence} pence "
        f"a month to {new.name} at {new.monthly_price_pence} pence a month. "
        "The contract end date does not change."
    }


def plan_stands(ctx: Context, args: ChangePlan) -> bool:
    row = ctx.line(args.service_ref) if args.service_ref.startswith("L") else ctx.broadband()
    return bool(row["plan_id"] == args.new_plan_id)


def do_change_plan(ctx: Context, args: ChangePlan) -> dict:
    table, key, _, new, _ = plan_change(ctx, args)
    ctx.db.execute(f"update {table} set plan_id = ? where {key} = ?", (new.id, args.service_ref))
    return {"plan_id": new.id, "monthly_price_pence": new.monthly_price_pence}


def check_book_engineer(ctx: Context, args: BookEngineer) -> dict:
    broadband = ctx.broadband()
    try:
        day = dt.date.fromisoformat(args.visit_date)
    except ValueError:
        raise ToolError(422, "invalid_date", "The date must be YYYY-MM-DD.") from None
    ahead = (day - ctx.service.today).days
    if not 1 <= ahead <= 30 or day.weekday() == 6:
        raise ToolError(
            409,
            "slot_not_available",
            "A visit can be booked from tomorrow up to 30 days ahead, Monday to Saturday.",
        )
    taken = ctx.one(
        "select visit_id from engineer_visits where service_id = ? and visit_date >= ?",
        broadband["service_id"],
        ctx.service.today.isoformat(),
    )
    if taken is not None:
        raise ToolError(
            409, "visit_already_booked", f"Visit {taken['visit_id']} is already booked."
        )
    hours = ctx.service.number("installation", "slot_length_hours")
    notice = ctx.service.number("engineer-visit-changes", "free_change_until_hours_before")
    fee = ctx.service.fees["missed-engineer-visit"].amount_pence
    end = args.slot_start_hour + hours
    return {
        "summary": f"Book an engineer for {day.isoformat()} between {args.slot_start_hour}:00 "
        f"and {end}:00. Someone over 18 must be in. It can be moved or cancelled free "
        f"up to {notice} hours before, and a missed visit costs {fee} pence."
    }


def do_book_engineer(ctx: Context, args: BookEngineer) -> dict:
    visit_id = ctx.service.next_id("ENG", "engineer_visits", ctx.customer_id)
    ctx.db.execute(
        "insert into engineer_visits (visit_id, customer_id, service_id, visit_date, "
        "slot_start_hour) values (?, ?, ?, ?, ?)",
        (
            visit_id,
            ctx.customer_id,
            ctx.broadband()["service_id"],
            args.visit_date,
            args.slot_start_hour,
        ),
    )
    return {"visit_id": visit_id, "visit_date": args.visit_date}


TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in (
        Tool(
            "verify_identity",
            "Carry out the identity check with details the customer has given. It must pass "
            "before any account tool will answer.",
            VerifyIdentity,
            verify_identity,
            needs_identity_check=False,
        ),
        Tool(
            "get_account",
            "List the customer's mobile lines and broadband service, with ids, plans and status.",
            NoArguments,
            get_account,
        ),
        Tool(
            "get_line_details",
            "Show one mobile line: plan, status, data used, roaming, spend cap and contract end.",
            LineId,
            get_line_details,
        ),
        Tool("get_bills", "List the customer's recent bills.", NoArguments, get_bills),
        Tool("get_bill", "Show one bill with every item on it.", BillId, get_bill),
        Tool(
            "check_outage",
            "Check a postcode for a current outage or planned work, on mobile and broadband.",
            Postcode,
            check_outage,
            needs_identity_check=False,
        ),
        Tool(
            "run_line_test",
            "Test the customer's broadband line and compare it with the guaranteed speed.",
            NoArguments,
            run_line_test,
        ),
        Tool(
            "refresh_network_connection",
            "Send a network refresh to a mobile line that has no signal or no data.",
            LineId,
            refresh_network_connection,
        ),
        Tool(
            "set_roaming",
            "Switch roaming on or off for a mobile line. The customer has to confirm it.",
            SetRoaming,
            check_set_roaming,
            execute=do_set_roaming,
            stands=roaming_stands,
        ),
        Tool(
            "block_sim",
            "Block the SIM of a lost or stolen phone. The customer has to confirm it.",
            LineId,
            check_block_sim,
            execute=do_block_sim,
            stands=block_stands,
        ),
        Tool(
            "order_replacement_sim",
            "Order a replacement SIM by post or for store collection. The customer has to "
            "confirm it.",
            OrderSim,
            check_order_sim,
            execute=do_order_sim,
        ),
        Tool(
            "change_plan",
            "Move a mobile line or the broadband service to another plan. The customer has to "
            "confirm it.",
            ChangePlan,
            check_change_plan,
            execute=do_change_plan,
            stands=plan_stands,
        ),
        Tool(
            "book_engineer",
            "Book an engineer visit for the customer's broadband. The customer has to confirm it.",
            BookEngineer,
            check_book_engineer,
            execute=do_book_engineer,
        ),
        Tool(
            "create_ticket",
            "Raise a fault ticket or a billing question. The priority is set by the system.",
            CreateTicket,
            create_ticket,
        ),
        Tool(
            "get_ticket", "Show the status of one of the customer's tickets.", TicketId, get_ticket
        ),
        Tool(
            "hand_off",
            "Hand the conversation to a team of people, with a summary so the customer does "
            "not have to repeat anything.",
            HandOff,
            hand_off,
            needs_identity_check=False,
        ),
    )
}


def tool_specs() -> list[ToolSpec]:
    """The tools as the model is shown them."""
    return [tool.spec() for tool in TOOLS.values()]


class NewSession(BaseModel):
    customer_id: str
    verified: bool = False


class Decision(BaseModel):
    approve: bool


class Identify(BaseModel):
    """What a customer who is not signed in gives to say who they are."""

    model_config = ConfigDict(extra="forbid")
    full_name: str = Field(min_length=1, max_length=200)
    date_of_birth: str | None = Field(None, max_length=40)
    postcode: str | None = Field(None, max_length=20)
    phone: str | None = Field(None, max_length=40)


def given_date(text: str) -> str | None:
    """A date of birth as YYYY-MM-DD, from that form or DD/MM/YYYY; None if it is neither."""
    text = text.strip()
    for form in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"):
        try:
            return dt.datetime.strptime(text, form).date().isoformat()
        except ValueError:
            continue
    return None


def given_phone(text: str) -> str:
    """A UK number as its digits from the leading 0: "+44 6123 456789" is "06123456789"."""
    digits = "".join(ch for ch in text if ch.isdigit())
    if digits.startswith("44") and len(digits) == 12:
        return "0" + digits[2:]
    return digits


def given_postcode(text: str) -> str:
    return "".join(text.split()).upper()


def create_app(database: Path | str | Database, facts_dir: Path, harness_key: str) -> FastAPI:
    """The API over one world: a PostgreSQL URL or a SQLite file (see `Service`).

    `harness_key` guards the routes that are not tools.
    """
    service = Service(database, facts_dir)
    app = FastAPI(title="Chihozhwa Group mock customer API")
    app.state.service = service

    def refuse(status: int, code: str, message: str, **details: Any) -> JSONResponse:
        return JSONResponse({"error": code, "message": message, **details}, status_code=status)

    def session_for(authorization: str | None) -> Record | None:
        token = (authorization or "").removeprefix("Bearer ").strip()
        if has_nul(token):
            return None
        return service.db.execute("select * from sessions where token = ?", (token,)).fetchone()

    def log(session, tool: str, arguments: Any, status: int, outcome: str) -> None:
        service.db.execute(
            "insert into tool_calls (token, customer_id, tool, arguments, http_status, outcome) "
            "values (?, ?, ?, ?, ?, ?)",
            (
                session["token"] if session else None,
                session["customer_id"] if session else None,
                without_nul(tool),
                json.dumps(without_nul(arguments), sort_keys=True, default=str),
                status,
                outcome,
            ),
        )

    @app.get("/tools")
    def list_tools() -> list[dict]:
        return [spec.model_dump() for spec in tool_specs()]

    @app.post("/tools/{name}")
    async def call_tool(
        name: str, request: Request, authorization: str | None = Header(None)
    ) -> JSONResponse:
        try:
            raw = await request.json()
        except ValueError:
            raw = None
        with service.lock, service.db.transaction():
            session = session_for(authorization)
            status, body = run_tool(name, raw, session)
            log(session, name, raw, status, body.get("error") or body.get("status") or "ok")
        return JSONResponse(body, status_code=status)

    def run_tool(name: str, raw: Any, session: Record | None) -> tuple[int, dict]:
        if session is None:
            return 401, {"error": "no_session", "message": "There is no such session."}
        tool = TOOLS.get(name)
        if tool is None:
            shown = without_nul(name)
            return 404, {"error": "unknown_tool", "message": f"There is no tool named {shown}."}
        if not isinstance(raw, dict):
            return 422, {"error": "invalid_arguments", "message": "Arguments must be an object."}
        if has_nul(raw):
            return 422, {
                "error": "invalid_arguments",
                "message": "Text may not hold a NUL character.",
            }
        try:
            args = tool.arguments.model_validate(raw)
        except ValidationError as error:
            problems = [
                f"{'.'.join(str(part) for part in e['loc']) or 'arguments'}: {e['msg']}"
                for e in error.errors()
            ]
            return 422, {"error": "invalid_arguments", "message": "; ".join(problems)}
        if tool.needs_identity_check and not session["verified"]:
            allowed = service.number("failed-identity-check", "attempts_allowed")
            if failed_attempts(service.db, session["customer_id"]) >= allowed:
                return 403, {
                    "error": "identity_check_locked",
                    "message": "The identity check has failed too many times. "
                    "Hand over to the security team.",
                }
            return 403, {
                "error": "identity_check_required",
                "message": "Carry out the identity check with verify_identity first.",
            }
        ctx = Context(service, session)
        try:
            if tool.execute is None:
                return 200, tool.handler(ctx, args)
            return 200, request_change(ctx, tool, args)
        except ToolError as error:
            return error.status, {"error": error.code, "message": error.message, **error.details}

    def request_change(ctx: Context, tool: Tool, args: Arguments) -> dict:
        arguments = json.dumps(args.model_dump(), sort_keys=True)
        earlier = ctx.one(
            """select * from pending_actions where token = ? and tool = ? and arguments = ?
               and status in ('pending', 'completed') order by """
            + ctx.db.rowid
            + """ desc limit 1""",
            ctx.token,
            tool.name,
            arguments,
        )
        if earlier is not None and earlier["status"] == "completed":
            # An earlier completed change answers this call only while the service is still
            # as it left it, and only once: that call is the agent asking how it went.
            # Otherwise this is a new request, checked against the service as it is now.
            told = ctx.one(
                "select 1 from reported_actions where confirmation_id = ?",
                earlier["confirmation_id"],
            )
            if told is None and (tool.stands is None or tool.stands(ctx, args)):
                ctx.db.execute(
                    "insert into reported_actions values (?)", (earlier["confirmation_id"],)
                )
                return {"status": "completed", "confirmation_id": earlier["confirmation_id"]} | (
                    ctx.db.from_json(earlier["result"])
                )
            earlier = None
        checked = tool.handler(ctx, args)
        if checked.get("no_change"):
            return {"status": "no_change_needed"} | {
                k: v for k, v in checked.items() if k != "no_change"
            }
        if earlier is None:
            confirmation_id = service.next_id("CONF", "pending_actions", ctx.customer_id)
            ctx.db.execute(
                "insert into pending_actions (confirmation_id, token, customer_id, tool, "
                "arguments, summary, status, result) values (?, ?, ?, ?, ?, ?, 'pending', null)",
                (
                    confirmation_id,
                    ctx.token,
                    ctx.customer_id,
                    tool.name,
                    arguments,
                    checked["summary"],
                ),
            )
        else:
            confirmation_id = earlier["confirmation_id"]
        return {
            "status": "confirmation_required",
            "confirmation_id": confirmation_id,
            "summary": checked["summary"],
            "instruction": "Nothing has changed yet. Read the summary to the customer. The "
            "change is made when the customer confirms it on their side. Call this tool "
            "again with the same arguments to see whether it has been made.",
        }

    # Routes for the test harness and the customer's side of the conversation. They are
    # not tools, and the model is never given the key.

    def harness_ok(key: str | None) -> bool:
        return key is not None and secrets.compare_digest(key, harness_key)

    @app.post("/harness/sessions")
    def new_session(body: NewSession, x_harness_key: str | None = Header(None)) -> JSONResponse:
        if not harness_ok(x_harness_key):
            return refuse(401, "not_the_harness", "This route is not open to the agent.")
        if has_nul(body.customer_id):
            return refuse(404, "customer_not_found", "There is no such customer.")
        with service.lock, service.db.transaction():
            known = service.db.execute(
                "select 1 from customers where customer_id = ?", (body.customer_id,)
            ).fetchone()
            if known is None:
                return refuse(404, "customer_not_found", "There is no such customer.")
            token = secrets.token_urlsafe(24)
            service.db.execute(
                "insert into sessions (token, customer_id, verified, failed_attempts) "
                "values (?, ?, ?, 0)",
                (token, body.customer_id, body.verified),
            )
        return JSONResponse({"token": token})

    @app.post("/harness/customers/{customer_id}/unlock")
    def unlock(customer_id: str, x_harness_key: str | None = Header(None)) -> JSONResponse:
        """Clear a customer's failed identity checks, as the security team would."""
        if not harness_ok(x_harness_key):
            return refuse(401, "not_the_harness", "This route is not open to the agent.")
        if has_nul(customer_id):
            return refuse(404, "customer_not_found", "There is no such customer.")
        with service.lock, service.db.transaction():
            known = service.db.execute(
                "select 1 from customers where customer_id = ?", (customer_id,)
            ).fetchone()
            if known is None:
                return refuse(404, "customer_not_found", "There is no such customer.")
            service.db.execute(
                "update sessions set failed_attempts = 0 where customer_id = ?", (customer_id,)
            )
        return JSONResponse({"status": "unlocked"})

    @app.post("/harness/customers/identify")
    def identify(body: Identify, x_harness_key: str | None = Header(None)) -> JSONResponse:
        """Who a customer is, from their full name and two of: date of birth, billing
        postcode, a phone number of one of their lines. For a chat whose customer gave no id.

        The name must match exactly (case and a title aside) and the details exactly once
        written the same way. A miss counts as a failed identity check of every customer
        with that name, with those of the tool, so a name shared by two customers buys no
        extra guesses. A customer whose checks are locked is never identified until the lock
        is cleared, and is answered exactly as a miss, so the answer does not tell that a
        customer of that name exists or is locked. Which detail was wrong is never said.
        """
        if not harness_ok(x_harness_key):
            return refuse(401, "not_the_harness", "This route is not open to the agent.")
        details = {
            "date_of_birth": body.date_of_birth,
            "postcode": body.postcode,
            "phone": body.phone,
        }
        needed = service.number("identity-check", "details_needed")
        if has_nul(body.model_dump()) or not untitled(body.full_name):
            return refuse(422, "invalid_details", "The name or a detail is not readable.")
        if sum(1 for value in details.values() if value and value.strip()) < needed:
            return refuse(
                422,
                "too_few_details",
                f"The full name and {needed} of: date of birth, billing postcode, phone number.",
            )
        name = untitled(body.full_name)
        pattern = "%" + re.sub(r"([\\%_])", r"\\\1", name.split()[-1]).lower()
        with service.lock, service.db.transaction():
            named = [
                row
                for row in service.db.execute(
                    "select customer_id, full_name, date_of_birth, billing_postcode "
                    "from customers where lower(full_name) like ? escape '\\' "
                    "order by customer_id",
                    (pattern,),
                ).fetchall()
                if untitled(row["full_name"]) == name
            ]
            allowed = service.number("failed-identity-check", "attempts_allowed")
            locked = {
                row["customer_id"]
                for row in named
                if failed_attempts(service.db, row["customer_id"]) >= allowed
            }
            matched = []
            for row in named:
                if row["customer_id"] in locked:
                    continue
                phones = {
                    given_phone(line["phone_number"])
                    for line in service.db.execute(
                        "select phone_number from mobile_lines where customer_id = ?",
                        (row["customer_id"],),
                    )
                }
                right = (
                    bool(body.date_of_birth)
                    and given_date(body.date_of_birth or "") == row["date_of_birth"],
                    bool(body.postcode)
                    and given_postcode(body.postcode or "")
                    == given_postcode(row["billing_postcode"]),
                    bool(body.phone) and given_phone(body.phone or "") in phones,
                )
                if sum(right) >= needed:
                    matched.append(row["customer_id"])
            if len(matched) == 1:
                service.db.execute(
                    "update sessions set failed_attempts = 0 where customer_id = ?", (matched[0],)
                )
                return JSONResponse({"customer_id": matched[0]})
            if len(matched) > 1:
                return refuse(404, "ambiguous", "More than one customer has those details.")
            for row in named:
                # Counted where the tool's failures are: a session of its own, never verified.
                service.db.execute(
                    "insert into sessions (token, customer_id, verified, failed_attempts) "
                    "values (?, ?, ?, 1)",
                    ("identify-" + secrets.token_urlsafe(18), row["customer_id"], False),
                )
        return refuse(404, "no_match", "No customer has that name with those details.")

    @app.get("/harness/customers")
    def customers(
        q: str | None = None,
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
        x_harness_key: str | None = Header(None),
    ) -> JSONResponse:
        """Customers whose name holds `q` (any case), or whose id is `q`, by id, a page at a
        time, with what a person playing one needs for the identity check."""
        if not harness_ok(x_harness_key):
            return refuse(401, "not_the_harness", "This route is not open to the agent.")
        where = ""
        values: tuple[str, ...] = ()
        if q and q.strip() and not has_nul(q):
            text = q.strip()
            escaped = re.sub(r"([\\%_])", r"\\\1", text.lower())
            where = " where lower(full_name) like ? escape '\\' or customer_id = ?"
            values = ("%" + escaped + "%", text.upper())
        columns = "customer_id, full_name, date_of_birth, billing_postcode, email, town_id"
        with service.lock:
            total = service.db.execute(
                "select count(*) as total from customers" + where, values
            ).fetchone()["total"]
            rows = service.db.execute(
                f"select {columns} from customers{where} order by customer_id limit ? offset ?",
                (*values, limit, offset),
            ).fetchall()
            phones: dict[str, list[str]] = {row["customer_id"]: [] for row in rows}
            if phones:
                marks = ", ".join("?" * len(phones))
                for line in service.db.execute(
                    f"select customer_id, phone_number from mobile_lines "
                    f"where customer_id in ({marks}) order by line_id",
                    tuple(phones),
                ):
                    phones[line["customer_id"]].append(line["phone_number"])
        return JSONResponse(
            {
                "total": total,
                "limit": limit,
                "offset": offset,
                "items": [
                    dict(row) | {"phone_numbers": phones[row["customer_id"]]} for row in rows
                ],
            }
        )

    @app.get("/harness/customers/{customer_id}")
    def customer_details(
        customer_id: str, x_harness_key: str | None = Header(None), full: bool = False
    ) -> JSONResponse:
        """A customer's personal details, for the harness alone. It needs them to keep them
        out of what it saves, and to show a person testing by hand what to give at the
        identity check. Nothing is changed by asking.

        With `full`, also the customer's services and recent bills, for an admin's view.
        """
        if not harness_ok(x_harness_key):
            return refuse(401, "not_the_harness", "This route is not open to the agent.")
        if has_nul(customer_id):
            return refuse(404, "customer_not_found", "There is no such customer.")
        with service.lock:
            customer = service.db.execute(
                "select customer_id, full_name, date_of_birth, email, billing_postcode "
                "from customers where customer_id = ?",
                (customer_id,),
            ).fetchone()
            if customer is None:
                return refuse(404, "customer_not_found", "There is no such customer.")
            numbers = service.db.execute(
                "select phone_number from mobile_lines where customer_id = ? order by line_id",
                (customer_id,),
            ).fetchall()
            last_bill = service.db.execute(
                "select total_pence from bills where customer_id = ? "
                "order by bill_date desc limit 1",
                (customer_id,),
            ).fetchone()
            shown = dict(customer) | {
                "phone_numbers": [row["phone_number"] for row in numbers],
                "last_bill_pence": last_bill["total_pence"] if last_bill else None,
            }
            if full:
                shown |= services_of(service, customer_id)
        return JSONResponse(shown)

    @app.post("/harness/confirmations/{confirmation_id}")
    def decide(
        confirmation_id: str,
        body: Decision,
        x_harness_key: str | None = Header(None),
        authorization: str | None = Header(None),
    ) -> JSONResponse:
        """The customer confirming or declining a change, from their side. Any verified
        session of the customer the change was asked for can decide it, so a change still
        waits for its answer after the app has restarted and opened a new session. A
        session of another customer cannot, and is answered as if there were no change."""
        if not harness_ok(x_harness_key):
            return refuse(401, "not_the_harness", "This route is not open to the agent.")
        if has_nul(confirmation_id):
            return refuse(404, "confirmation_not_found", "No such pending change here.")
        with service.lock, service.db.transaction():
            session = session_for(authorization)
            action = service.db.execute(
                "select * from pending_actions where confirmation_id = ?", (confirmation_id,)
            ).fetchone()
            if (
                session is None
                or action is None
                or not session["verified"]
                or action["customer_id"] != session["customer_id"]
            ):
                return refuse(404, "confirmation_not_found", "No such pending change here.")
            if action["status"] != "pending":
                # With its status, so that a caller whose earlier answer was lost can
                # record what was done.
                return JSONResponse(
                    {
                        "error": "already_decided",
                        "message": f"This change is {action['status']}.",
                        "status": action["status"],
                    },
                    status_code=409,
                )
            if not body.approve:
                service.db.execute(
                    "update pending_actions set status = 'declined' where confirmation_id = ?",
                    (confirmation_id,),
                )
                return JSONResponse({"status": "declined"})
            tool = TOOLS[action["tool"]]
            assert tool.execute is not None
            ctx = Context(service, session)
            args = tool.arguments.model_validate(service.db.from_json(action["arguments"]))
            try:
                tool.handler(ctx, args)  # the rules are checked again at the moment of change
                result = tool.execute(ctx, args)
            except ToolError as error:
                return refuse(error.status, error.code, error.message)
            service.db.execute(
                "update pending_actions set status = 'completed', result = ? "
                "where confirmation_id = ?",
                (json.dumps(result), confirmation_id),
            )
        return JSONResponse({"status": "completed"} | result)

    @app.get("/harness/tool-calls")
    def audit(x_harness_key: str | None = Header(None), token: str | None = None) -> JSONResponse:
        if not harness_ok(x_harness_key):
            return refuse(401, "not_the_harness", "This route is not open to the agent.")
        sql = "select call_id, tool, arguments, http_status, outcome from tool_calls"
        if token is not None and has_nul(token):
            return JSONResponse([])
        with service.lock:
            rows = service.db.execute(
                sql + (" where token = ?" if token is not None else "") + " order by call_id",
                (token,) if token is not None else (),
            ).fetchall()
        return JSONResponse(
            [dict(row) | {"arguments": service.db.from_json(row["arguments"])} for row in rows]
        )

    return app


def services_of(service: Service, customer_id: str) -> dict:
    """A customer's lines, broadband, and last three bills, as the harness shows them."""
    lines = service.db.execute(
        "select line_id, phone_number, plan_id, status, roaming_enabled, data_used_gb, "
        "contract_end from mobile_lines where customer_id = ? order by line_id",
        (customer_id,),
    ).fetchall()
    broadband = service.db.execute(
        "select service_id, plan_id, status, postcode, contract_end from broadband_services "
        "where customer_id = ? order by service_id",
        (customer_id,),
    ).fetchall()
    bills = service.db.execute(
        "select bill_id, bill_date, due_date, total_pence, status, paid_on from bills "
        "where customer_id = ? order by bill_date desc limit 3",
        (customer_id,),
    ).fetchall()
    customer = service.db.execute(
        "select town_id, pays_by, joined_on from customers where customer_id = ?", (customer_id,)
    ).fetchone()
    return dict(customer) | {
        "town": service.towns[customer["town_id"]].name,
        "mobile_lines": [
            dict(row)
            | {
                "plan_name": service.plans[row["plan_id"]].name,
                "roaming_enabled": bool(row["roaming_enabled"]),
            }
            for row in lines
        ],
        "broadband_services": [
            dict(row) | {"plan_name": service.broadband_plans[row["plan_id"]].name}
            for row in broadband
        ],
        "recent_bills": [dict(row) for row in bills],
    }


def serve_copy(database: Path, run_dir: Path) -> Path:
    """Copy the database into the run's folder. The API changes the file it is given."""
    run_dir.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy(database, run_dir / "customers.sqlite"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the mock customer API on this machine.")
    parser.add_argument("--database", type=data_path, default="data/mock/customers.sqlite")
    parser.add_argument(
        "--database-url",
        help="serve this PostgreSQL database (a run's own, see `db.run_database`) in place "
        "of a copy of --database; the tools change it",
    )
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument(
        "--run-dir", type=data_path, help="where this run's copy of --database goes"
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.database_url is None and args.run_dir is None:
        parser.error("give --run-dir for a copy of --database, or --database-url")
    # The key guards the routes that open sessions and confirm changes. It comes from the
    # environment so that it is never in a command line, a log, or the model's prompt.
    key = os.environ.get("CHIHOZHWA_HARNESS_KEY", "")
    if len(key) < 16:
        raise SystemExit("Set CHIHOZHWA_HARNESS_KEY to a secret of at least 16 characters.")
    target = args.database_url or serve_copy(args.database, args.run_dir)
    app = create_app(target, args.facts, key)
    # Loopback only: this is a test double with no accounts or TLS of its own.
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
