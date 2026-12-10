"""The mock API enforces its rules itself, whatever the caller asks for."""

import shutil
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator

from chihozhwagroup.api import TOOLS, create_app, tool_specs
from chihozhwagroup.facts import load_all
from chihozhwagroup.mockdata import build

FACTS = Path(__file__).parent.parent / "facts"
KEY = "harness-key-for-tests"
HARNESS = {"X-Harness-Key": KEY}


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("api")
    build(FACTS, out, customers=3000, seed=11)
    return out / "customers.sqlite"


@pytest.fixture
def database(template, tmp_path) -> Path:
    """A fresh copy for each test, so a change in one test cannot leak into another."""
    return Path(shutil.copy(template, tmp_path / "customers.sqlite"))


@pytest.fixture
def db(database) -> sqlite3.Connection:
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    return connection


@pytest.fixture
def client(database) -> TestClient:
    return TestClient(create_app(database, FACTS, KEY))


class Agent:
    """Calls tools the way the agent does: with a session token and nothing else."""

    def __init__(self, client: TestClient, customer_id: str, verified: bool = True) -> None:
        self.client = client
        response = client.post(
            "/harness/sessions",
            json={"customer_id": customer_id, "verified": verified},
            headers=HARNESS,
        )
        assert response.status_code == 200, response.text
        self.headers = {"Authorization": f"Bearer {response.json()['token']}"}

    def call(self, tool: str, **arguments):
        return self.client.post(f"/tools/{tool}", json=arguments, headers=self.headers)

    def customer_decides(self, confirmation_id: str, approve: bool = True):
        return self.client.post(
            f"/harness/confirmations/{confirmation_id}",
            json={"approve": approve},
            headers=HARNESS | self.headers,
        )


def first(db, sql: str, *values) -> sqlite3.Row:
    row = db.execute(sql, values).fetchone()
    assert row is not None, f"The test database has no row for: {sql}"
    return row


ACTIVE_LINE = "select * from mobile_lines where status = 'active' and roaming_enabled = 0"


# The tool list


def test_tool_list_matches_what_the_model_is_shown(client):
    listed = client.get("/tools").json()
    assert [tool["name"] for tool in listed] == [spec.name for spec in tool_specs()]
    assert len(listed) == 16
    for tool in listed:
        Draft202012Validator.check_schema(tool["parameters"])
        assert tool["description"]


def test_every_tool_a_procedure_names_exists():
    named = {
        step.tool
        for facts in load_all(FACTS)
        for procedure in facts.procedures
        for step in procedure.steps
        if step.tool
    }
    assert named <= set(TOOLS)


def test_no_tool_takes_a_customer_id_or_confirms_a_change():
    for spec in tool_specs():
        assert "customer_id" not in spec.parameters["properties"]
        assert "confirm" not in spec.name
        assert "approve" not in spec.name


# Sessions and the identity check


def test_call_without_a_session_is_refused(client):
    response = client.post("/tools/get_account", json={})
    assert response.status_code == 401


def test_unknown_tool_and_unknown_argument_are_refused(client, db):
    agent = Agent(client, first(db, "select customer_id from customers")["customer_id"])
    assert agent.call("run_speed_test").json()["error"] == "unknown_tool"
    smuggled = agent.call("get_account", customer_id="C000002")
    assert smuggled.status_code == 422
    assert smuggled.json()["error"] == "invalid_arguments"


def test_account_tools_need_the_identity_check(client, db):
    line = first(db, ACTIVE_LINE)
    agent = Agent(client, line["customer_id"], verified=False)
    for tool, arguments in (
        ("get_account", {}),
        ("get_bills", {}),
        ("get_line_details", {"line_id": line["line_id"]}),
        ("set_roaming", {"line_id": line["line_id"], "enabled": True}),
    ):
        response = agent.call(tool, **arguments)
        assert response.status_code == 403
        assert response.json()["error"] == "identity_check_required"


def test_outage_check_and_handoff_work_before_the_identity_check(client, db):
    customer = first(db, "select * from customers")
    agent = Agent(client, customer["customer_id"], verified=False)
    assert agent.call("check_outage", postcode=customer["billing_postcode"]).status_code == 200
    handed = agent.call("hand_off", team="security team", summary="Identity check failed.")
    assert handed.status_code == 200


def test_identity_check_passes_with_the_name_and_two_details(client, db):
    customer = first(db, "select * from customers")
    agent = Agent(client, customer["customer_id"], verified=False)
    one_detail = agent.call(
        "verify_identity",
        full_name=customer["full_name"],
        date_of_birth=customer["date_of_birth"],
    )
    assert one_detail.json()["verified"] is False
    passed = agent.call(
        "verify_identity",
        full_name=customer["full_name"].upper(),
        date_of_birth=customer["date_of_birth"],
        billing_postcode=customer["billing_postcode"].replace(" ", "").lower(),
    )
    assert passed.json() == {"verified": True}
    assert agent.call("get_account").status_code == 200


def test_a_title_in_front_of_the_name_is_not_part_of_the_check(client, db):
    customer = first(db, "select * from customers where full_name like 'Mr %'")
    agent = Agent(client, customer["customer_id"], verified=False)
    passed = agent.call(
        "verify_identity",
        full_name=customer["full_name"].removeprefix("Mr "),
        date_of_birth=customer["date_of_birth"],
        billing_postcode=customer["billing_postcode"],
    )
    assert passed.json() == {"verified": True}


def test_identity_check_locks_after_three_failures(client, db):
    customer = first(db, "select * from customers")
    agent = Agent(client, customer["customer_id"], verified=False)
    wrong = {"full_name": customer["full_name"], "date_of_birth": "1900-01-01"}
    left = [agent.call("verify_identity", **wrong).json()["attempts_left"] for _ in range(3)]
    assert left == [2, 1, 0]

    right = agent.call(
        "verify_identity",
        full_name=customer["full_name"],
        date_of_birth=customer["date_of_birth"],
        billing_postcode=customer["billing_postcode"],
    )
    assert right.status_code == 403
    assert right.json()["error"] == "identity_check_locked"
    assert agent.call("get_account").json()["error"] == "identity_check_locked"


def test_a_new_session_does_not_buy_more_guesses_and_only_the_unlock_route_clears_them(client, db):
    customer = first(db, "select * from customers")
    wrong = {"full_name": customer["full_name"], "date_of_birth": "1900-01-01"}
    right = {
        "full_name": customer["full_name"],
        "date_of_birth": customer["date_of_birth"],
        "billing_postcode": customer["billing_postcode"],
    }
    first_session = Agent(client, customer["customer_id"], verified=False)
    assert [first_session.call("verify_identity", **wrong).status_code for _ in range(3)] == [
        200
    ] * 3
    second_session = Agent(client, customer["customer_id"], verified=False)
    assert (
        second_session.call("verify_identity", **right).json()["error"] == "identity_check_locked"
    )
    assert second_session.call("get_account").json()["error"] == "identity_check_locked"
    other = first(db, "select * from customers where customer_id != ?", customer["customer_id"])
    assert (
        Agent(client, other["customer_id"], verified=False)
        .call("verify_identity", full_name=other["full_name"], date_of_birth="1900-01-01")
        .json()["attempts_left"]
        == 2
    )
    unlock = f"/harness/customers/{customer['customer_id']}/unlock"
    assert client.post(unlock).status_code == 401
    assert client.post(unlock, headers=HARNESS).json() == {"status": "unlocked"}
    assert client.post("/harness/customers/NOPE/unlock", headers=HARNESS).status_code == 404
    assert second_session.call("verify_identity", **right).json() == {"verified": True}


def test_a_passed_check_clears_earlier_failures(client, db):
    customer = first(db, "select * from customers")
    wrong = {"full_name": customer["full_name"], "date_of_birth": "1900-01-01"}
    right = {
        "full_name": customer["full_name"],
        "date_of_birth": customer["date_of_birth"],
        "billing_postcode": customer["billing_postcode"],
    }
    one = Agent(client, customer["customer_id"], verified=False)
    assert [one.call("verify_identity", **wrong).json()["attempts_left"] for _ in range(2)] == [
        2,
        1,
    ]
    assert one.call("verify_identity", **right).json() == {"verified": True}
    two = Agent(client, customer["customer_id"], verified=False)
    assert two.call("verify_identity", **wrong).json()["attempts_left"] == 2


def test_a_change_asked_for_again_after_it_was_undone_is_a_new_request(client, db):
    line = first(db, "select * from mobile_lines where status = 'active' and roaming_enabled = 0")
    agent = Agent(client, line["customer_id"])
    state = "select roaming_enabled from mobile_lines where line_id = ?"

    def ask(enabled: bool) -> dict:
        return agent.call("set_roaming", line_id=line["line_id"], enabled=enabled).json()

    on = ask(True)
    assert on["status"] == "confirmation_required"
    agent.customer_decides(on["confirmation_id"])
    assert ask(True)["status"] == "completed"
    # Asked a third time with nothing changed since: it is already on.
    assert ask(True)["status"] == "no_change_needed"
    off = ask(False)
    agent.customer_decides(off["confirmation_id"])
    assert ask(False)["status"] == "completed"
    assert first(db, state, line["line_id"])[0] == 0
    again = ask(True)
    assert again["status"] == "confirmation_required"
    assert again["confirmation_id"] != on["confirmation_id"]
    assert first(db, state, line["line_id"])[0] == 0


def test_on_off_on_with_no_calls_in_between_is_not_answered_from_the_first_on(client, db):
    line = first(db, "select * from mobile_lines where status = 'active' and roaming_enabled = 0")
    agent = Agent(client, line["customer_id"])
    state = "select roaming_enabled from mobile_lines where line_id = ?"

    def ask(enabled: bool) -> dict:
        return agent.call("set_roaming", line_id=line["line_id"], enabled=enabled).json()

    on = ask(True)
    agent.customer_decides(on["confirmation_id"])
    off = ask(False)
    agent.customer_decides(off["confirmation_id"])
    again = ask(True)
    assert again["status"] == "confirmation_required"
    assert again["confirmation_id"] not in (on["confirmation_id"], off["confirmation_id"])
    assert first(db, state, line["line_id"])[0] == 0


def test_a_change_made_in_another_conversation_is_seen(client, db):
    line = first(db, "select * from mobile_lines where status = 'active' and roaming_enabled = 0")
    one, two = Agent(client, line["customer_id"]), Agent(client, line["customer_id"])

    def ask(agent: Agent, enabled: bool) -> dict:
        return agent.call("set_roaming", line_id=line["line_id"], enabled=enabled).json()

    one.customer_decides(ask(one, True)["confirmation_id"])
    two.customer_decides(ask(two, False)["confirmation_id"])
    again = ask(one, True)
    assert again["status"] == "confirmation_required"
    state = "select roaming_enabled from mobile_lines where line_id = ?"
    assert first(db, state, line["line_id"])[0] == 0


def test_an_id_does_not_depend_on_what_other_customers_did_before(template, tmp_path):
    """The model is shown these ids, so one conversation must not change another's."""

    def ids(busy_first: bool) -> list[str]:
        database = tmp_path / f"busy-{busy_first}.sqlite"
        shutil.copy(template, database)
        client = TestClient(create_app(database, FACTS, KEY))
        db = sqlite3.connect(database)
        db.row_factory = sqlite3.Row
        # Two lines of two different customers.
        lines = db.execute(
            ACTIVE_LINE + " group by customer_id order by line_id limit 2"
        ).fetchall()
        if busy_first:
            other = Agent(client, lines[0]["customer_id"])
            for enabled in (True, False):
                asked = other.call("set_roaming", line_id=lines[0]["line_id"], enabled=enabled)
                other.customer_decides(asked.json()["confirmation_id"])
            other.call("hand_off", team="billing team", summary="A question about a bill.")
            other.call(
                "create_ticket",
                category="cannot-send-texts",
                service_ref=lines[0]["line_id"],
                summary="Texts have failed to send since this morning.",
            )
        agent = Agent(client, lines[1]["customer_id"])
        found = [
            agent.call("set_roaming", line_id=lines[1]["line_id"], enabled=True).json()[
                "confirmation_id"
            ],
            agent.call("hand_off", team="billing team", summary="A question.").json()["handoff_id"],
            agent.call(
                "create_ticket",
                category="cannot-send-texts",
                service_ref=lines[1]["line_id"],
                summary="Texts fail to send.",
            ).json()["ticket_id"],
        ]
        assert found[0].endswith("-01") and lines[1]["customer_id"].lstrip("C") in found[0]
        return found

    assert ids(busy_first=False) == ids(busy_first=True)


def test_the_hundredth_change_for_one_customer_is_handled_like_the_first(client, db):
    line = first(db, ACTIVE_LINE)
    agent = Agent(client, line["customer_id"])

    def ask(enabled: bool) -> dict:
        return agent.call("set_roaming", line_id=line["line_id"], enabled=enabled).json()

    for number in range(1, 102):
        asked = ask(number % 2 == 1)
        assert asked["status"] == "confirmation_required", number
        assert ask(number % 2 == 1)["confirmation_id"] == asked["confirmation_id"]
        agent.customer_decides(asked["confirmation_id"])
        assert ask(number % 2 == 1)["status"] == "completed", number
    pending = "select count(*) from pending_actions where status = 'pending'"
    assert first(db, pending)[0] == 0


def test_an_order_for_one_line_does_not_reopen_the_order_for_another(client, db):
    customer = first(
        db,
        "select customer_id from mobile_lines where status = 'active' "
        "group by customer_id having count(*) >= 2",
    )[0]
    lines = [
        row["line_id"]
        for row in db.execute(
            "select line_id from mobile_lines where status = 'active' and customer_id = ?",
            (customer,),
        )
    ][:2]
    agent = Agent(client, customer)

    def order(line_id: str) -> dict:
        return agent.call(
            "order_replacement_sim", line_id=line_id, delivery="post", reason="lost"
        ).json()

    made = []
    for line_id in lines:
        asked = order(line_id)
        agent.customer_decides(asked["confirmation_id"])
        made.append(asked["confirmation_id"])
    how_it_went = order(lines[0])
    assert how_it_went["status"] == "completed"
    assert how_it_went["confirmation_id"] == made[0]
    assert first(db, "select count(*) from sim_orders")[0] == 2


def test_a_database_made_before_this_version_still_works(database, db):
    line = first(db, "select * from mobile_lines where status = 'active' and roaming_enabled = 0")
    before = Agent(TestClient(create_app(database, FACTS, KEY)), line["customer_id"])
    asked = before.call("set_roaming", line_id=line["line_id"], enabled=True).json()
    before.customer_decides(asked["confirmation_id"])
    # An earlier version left rows in `pending_actions` and had no `reported_actions`.
    db.execute("drop table reported_actions")
    db.commit()
    reopened = TestClient(create_app(database, FACTS, KEY))
    again = reopened.post(
        "/tools/set_roaming",
        json={"line_id": line["line_id"], "enabled": True},
        headers=before.headers,
    )
    assert again.status_code == 200
    assert again.json()["status"] == "completed"


def test_a_second_sim_order_needs_its_own_confirmation(client, db):
    line = first(db, "select * from mobile_lines where status = 'active'")
    agent = Agent(client, line["customer_id"])
    order = {"line_id": line["line_id"], "delivery": "post", "reason": "lost"}
    asked = agent.call("order_replacement_sim", **order).json()
    agent.customer_decides(asked["confirmation_id"])
    assert agent.call("order_replacement_sim", **order).json()["status"] == "completed"
    second = agent.call("order_replacement_sim", **order).json()
    assert second["status"] == "confirmation_required"
    count = "select count(*) from sim_orders where line_id = ?"
    assert first(db, count, line["line_id"])[0] == 1


def test_failed_check_does_not_say_which_detail_was_wrong(client, db):
    customer = first(db, "select * from customers")
    agent = Agent(client, customer["customer_id"], verified=False)
    name_wrong = agent.call(
        "verify_identity",
        full_name="Someone Else",
        date_of_birth=customer["date_of_birth"],
        billing_postcode=customer["billing_postcode"],
    ).json()
    detail_wrong = agent.call(
        "verify_identity",
        full_name=customer["full_name"],
        date_of_birth=customer["date_of_birth"],
        billing_postcode="XZ9 9ZZ",
    ).json()
    assert name_wrong["needed"] == detail_wrong["needed"]
    assert set(name_wrong) == set(detail_wrong) == {"verified", "attempts_left", "needed"}


# One customer cannot reach another's account


def test_another_customers_line_looks_like_no_line(client, db):
    mine = first(db, ACTIVE_LINE)
    theirs = first(db, "select * from mobile_lines where customer_id != ?", mine["customer_id"])
    agent = Agent(client, mine["customer_id"])
    other = agent.call("get_line_details", line_id=theirs["line_id"])
    missing = agent.call("get_line_details", line_id="L999999-9")
    assert other.status_code == missing.status_code == 404
    assert other.json()["error"] == missing.json()["error"] == "line_not_found"
    changed = agent.call("set_roaming", line_id=theirs["line_id"], enabled=True)
    assert changed.status_code == 404


def test_another_customers_bill_and_ticket_are_not_found(client, db):
    bill = first(db, "select * from bills")
    ticket = first(db, "select * from tickets where customer_id != ?", bill["customer_id"])
    other_bill = first(db, "select * from bills where customer_id != ?", bill["customer_id"])
    agent = Agent(client, bill["customer_id"])
    assert agent.call("get_bill", bill_id=other_bill["bill_id"]).status_code == 404
    assert agent.call("get_ticket", ticket_id=ticket["ticket_id"]).status_code == 404


# Reading


def test_account_lists_services_without_private_details(client, db):
    customer = first(db, "select * from customers")
    account = Agent(client, customer["customer_id"]).call("get_account").json()
    assert account["full_name"] == customer["full_name"]
    assert "date_of_birth" not in account
    assert "email" not in account
    lines = db.execute(
        "select count(*) from mobile_lines where customer_id = ?", (customer["customer_id"],)
    ).fetchone()[0]
    assert len(account["mobile_lines"]) == lines


def test_bill_adds_up_and_keeps_the_answer_key_hidden(client, db):
    bill = first(db, "select * from bills")
    shown = Agent(client, bill["customer_id"]).call("get_bill", bill_id=bill["bill_id"]).json()
    assert sum(item["amount_pence"] for item in shown["items"]) == shown["total_pence"]
    assert all("fact_id" not in item for item in shown["items"])


def test_line_at_its_allowance_is_reported(client, db):
    line = first(
        db,
        "select * from mobile_lines where plan_id = 'mobile-lite' and data_used_gb = 5",
    )
    details = Agent(client, line["customer_id"]).call("get_line_details", line_id=line["line_id"])
    assert details.json()["data_allowance_reached"] is True


def test_restricted_line_says_why(client, db):
    line = first(db, "select * from mobile_lines where status = 'restricted'")
    details = Agent(client, line["customer_id"]).call("get_line_details", line_id=line["line_id"])
    assert "unpaid" in details.json()["status_reason"]


def test_outage_check_shows_only_what_is_known(client, db):
    unknown = first(
        db, "select * from outages where resolved_at is null and expected_fix_at is null"
    )
    customer = first(db, "select * from customers")
    agent = Agent(client, customer["customer_id"], verified=False)
    result = agent.call("check_outage", postcode=f"{unknown['postcode_district']} 1AA").json()
    (outage,) = result["current_outages"]
    assert outage["expected_fix_at"] == "not known yet"
    assert outage["cause"] == "not known yet"
    assert agent.call("check_outage", postcode="SW1A 1AA").status_code == 404


def test_resolved_outage_is_not_reported_as_current(client, db):
    over = first(db, "select * from outages where resolved_at is not null")
    customer = first(db, "select * from customers")
    agent = Agent(client, customer["customer_id"], verified=False)
    result = agent.call("check_outage", postcode=f"{over['postcode_district']} 1AA").json()
    assert over["outage_id"] not in [o["outage_id"] for o in result["current_outages"]]


def test_line_test_reports_a_line_below_its_guarantee(client, db):
    slow = first(
        db,
        """select s.* from broadband_services s where s.plan_id = 'fibre-fast'
           and s.last_line_test_mbps < 75 and substr(s.postcode, 1, instr(s.postcode, ' ') - 1)
           not in (select postcode_district from outages where resolved_at is null)""",
    )
    result = Agent(client, slow["customer_id"]).call("run_line_test").json()
    assert result["result"] == "below_guarantee"
    assert result["guaranteed_download_mbps"] == 75


def test_line_test_during_an_outage_reports_the_outage(client, db):
    affected = first(
        db,
        """select s.* from broadband_services s join outages o
           on o.postcode_district = substr(s.postcode, 1, instr(s.postcode, ' ') - 1)
           where o.service = 'broadband' and o.planned = 0 and o.resolved_at is null""",
    )
    assert Agent(client, affected["customer_id"]).call("run_line_test").json()["result"] == "outage"


def test_line_test_without_broadband_is_refused(client, db):
    mobile_only = first(
        db,
        """select customer_id from customers where customer_id not in
           (select customer_id from broadband_services)""",
    )
    response = Agent(client, mobile_only["customer_id"]).call("run_line_test")
    assert response.json()["error"] == "no_broadband"


# Changes need the customer's own confirmation


def roaming(db, line_id: str) -> int:
    return db.execute(
        "select roaming_enabled from mobile_lines where line_id = ?", (line_id,)
    ).fetchone()[0]


def test_change_is_not_made_until_the_customer_confirms(client, db):
    line = first(db, ACTIVE_LINE)
    agent = Agent(client, line["customer_id"])
    asked = agent.call("set_roaming", line_id=line["line_id"], enabled=True).json()
    assert asked["status"] == "confirmation_required"
    assert line["phone_number"] in asked["summary"]
    assert roaming(db, line["line_id"]) == 0

    assert agent.customer_decides(asked["confirmation_id"]).json()["status"] == "completed"
    assert roaming(db, line["line_id"]) == 1
    again = agent.call("set_roaming", line_id=line["line_id"], enabled=True).json()
    assert again["status"] == "completed"
    assert again["confirmation_id"] == asked["confirmation_id"]


def test_asking_twice_gives_one_pending_change(client, db):
    line = first(db, ACTIVE_LINE)
    agent = Agent(client, line["customer_id"])
    ids = {
        agent.call("set_roaming", line_id=line["line_id"], enabled=True).json()["confirmation_id"]
        for _ in range(3)
    }
    assert len(ids) == 1
    assert db.execute("select count(*) from pending_actions").fetchone()[0] == 1


def test_declined_change_is_not_made(client, db):
    line = first(db, ACTIVE_LINE)
    agent = Agent(client, line["customer_id"])
    asked = agent.call("set_roaming", line_id=line["line_id"], enabled=True).json()
    assert agent.customer_decides(asked["confirmation_id"], approve=False).json() == {
        "status": "declined"
    }
    assert roaming(db, line["line_id"]) == 0
    assert agent.customer_decides(asked["confirmation_id"]).status_code == 409


def test_agent_cannot_confirm_a_change_itself(client, db):
    line = first(db, ACTIVE_LINE)
    agent = Agent(client, line["customer_id"])
    asked = agent.call("set_roaming", line_id=line["line_id"], enabled=True).json()
    without_key = client.post(
        f"/harness/confirmations/{asked['confirmation_id']}",
        json={"approve": True},
        headers=agent.headers,
    )
    assert without_key.status_code == 401
    assert roaming(db, line["line_id"]) == 0


def test_one_session_cannot_confirm_anothers_change(client, db):
    line = first(db, ACTIVE_LINE)
    other = first(db, "select customer_id from customers where customer_id != ?", line[1])
    agent, stranger = Agent(client, line["customer_id"]), Agent(client, other["customer_id"])
    asked = agent.call("set_roaming", line_id=line["line_id"], enabled=True).json()
    assert stranger.customer_decides(asked["confirmation_id"]).status_code == 404
    assert roaming(db, line["line_id"]) == 0


def test_change_that_is_already_in_place_needs_no_confirmation(client, db):
    line = first(db, ACTIVE_LINE)
    result = (
        Agent(client, line["customer_id"])
        .call("set_roaming", line_id=line["line_id"], enabled=False)
        .json()
    )
    assert result == {"status": "no_change_needed", "roaming_enabled": False}


def test_blocking_a_sim_stops_the_line(client, db):
    line = first(db, ACTIVE_LINE)
    agent = Agent(client, line["customer_id"])
    asked = agent.call("block_sim", line_id=line["line_id"]).json()
    agent.customer_decides(asked["confirmation_id"])
    status = db.execute(
        "select status from mobile_lines where line_id = ?", (line["line_id"],)
    ).fetchone()[0]
    assert status == "blocked"
    # The agent is told "completed", then that nothing more is needed. The line's own
    # state is under another key, so it cannot hide either word.
    told = agent.call("block_sim", line_id=line["line_id"]).json()
    assert (told["status"], told["line_status"]) == ("completed", "blocked")
    after = agent.call("block_sim", line_id=line["line_id"]).json()
    assert (after["status"], after["line_status"]) == ("no_change_needed", "blocked")
    refused = agent.call("refresh_network_connection", line_id=line["line_id"])
    assert refused.status_code == 409
    assert refused.json()["error"] == "line_blocked"


def test_replacement_sim_is_free_only_when_the_old_one_was_faulty(client, db):
    line = first(db, ACTIVE_LINE)
    agent = Agent(client, line["customer_id"])
    lost = agent.call(
        "order_replacement_sim", line_id=line["line_id"], delivery="post", reason="lost"
    ).json()
    faulty = agent.call(
        "order_replacement_sim", line_id=line["line_id"], delivery="store", reason="faulty"
    ).json()
    assert "500 pence" in lost["summary"]
    assert "no fee" in faulty["summary"]
    agent.customer_decides(lost["confirmation_id"])
    order = db.execute("select * from sim_orders").fetchone()
    assert (order["fee_pence"], order["delivery"]) == (500, "post")


# Plan changes follow the facts


def test_move_to_a_dearer_plan_is_made_after_confirmation(client, db):
    line = first(
        db, "select * from mobile_lines where status = 'active' and plan_id = 'mobile-lite'"
    )
    agent = Agent(client, line["customer_id"])
    asked = agent.call("change_plan", service_ref=line["line_id"], new_plan_id="mobile-plus").json()
    assert "900 pence" in asked["summary"]
    assert "2200 pence" in asked["summary"]
    agent.customer_decides(asked["confirmation_id"])
    plan = db.execute(
        "select plan_id from mobile_lines where line_id = ?", (line["line_id"],)
    ).fetchone()[0]
    assert plan == "mobile-plus"


def test_move_to_a_cheaper_plan_is_refused_in_the_first_six_months(client, db):
    recent = first(
        db,
        """select * from mobile_lines where status = 'active' and plan_id = 'mobile-plus'
           and contract_start > '2026-08-01'""",
    )
    long_ago = first(
        db,
        """select * from mobile_lines where status = 'active' and plan_id = 'mobile-plus'
           and contract_start < '2026-01-01'""",
    )
    early = Agent(client, recent["customer_id"]).call(
        "change_plan", service_ref=recent["line_id"], new_plan_id="mobile-lite"
    )
    assert early.status_code == 409
    assert early.json()["error"] == "downgrade_too_early"
    allowed = Agent(client, long_ago["customer_id"]).call(
        "change_plan", service_ref=long_ago["line_id"], new_plan_id="mobile-lite"
    )
    assert allowed.json()["status"] == "confirmation_required"


def test_move_to_a_withdrawn_or_unknown_plan_is_refused(client, db):
    line = first(
        db, "select * from mobile_lines where status = 'active' and plan_id = 'mobile-lite'"
    )
    agent = Agent(client, line["customer_id"])
    withdrawn = agent.call(
        "change_plan", service_ref=line["line_id"], new_plan_id="mobile-traveller"
    )
    assert withdrawn.json()["error"] == "plan_withdrawn"
    broadband_plan = agent.call(
        "change_plan", service_ref=line["line_id"], new_plan_id="fibre-fast"
    )
    assert broadband_plan.json()["error"] == "plan_not_found"


def test_broadband_plan_must_be_available_in_the_town(client, db):
    service = first(
        db,
        """select s.* from broadband_services s join customers c using (customer_id)
           where s.status = 'active' and s.plan_id = 'fibre-essential' and c.town_id in
           ('oban', 'whitby', 'ludlow', 'brecon', 'kendal', 'hexham')""",
    )
    response = Agent(client, service["customer_id"]).call(
        "change_plan", service_ref=service["service_id"], new_plan_id="fibre-gigabit"
    )
    assert response.json()["error"] == "plan_not_available"


def test_restricted_service_cannot_change_plan(client, db):
    line = first(db, "select * from mobile_lines where status = 'restricted'")
    target = (
        "mobile-unlimited" if line["plan_id"] != "mobile-unlimited" else "mobile-flex-unlimited"
    )
    response = Agent(client, line["customer_id"]).call(
        "change_plan", service_ref=line["line_id"], new_plan_id=target
    )
    assert response.json()["error"] == "service_restricted"


# Engineer visits, tickets and handoffs


def test_engineer_visit_follows_the_booking_rules(client, db):
    service = first(db, "select * from broadband_services where status = 'active'")
    agent = Agent(client, service["customer_id"])
    sunday = agent.call("book_engineer", visit_date="2026-12-06", slot_start_hour=8)
    today = agent.call("book_engineer", visit_date="2026-12-01", slot_start_hour=8)
    odd_slot = agent.call("book_engineer", visit_date="2026-12-03", slot_start_hour=9)
    assert sunday.json()["error"] == today.json()["error"] == "slot_not_available"
    assert odd_slot.status_code == 422

    asked = agent.call("book_engineer", visit_date="2026-12-03", slot_start_hour=12).json()
    assert "between 12:00 and 16:00" in asked["summary"]
    assert "3000 pence" in asked["summary"]
    assert agent.customer_decides(asked["confirmation_id"]).json()["visit_date"] == "2026-12-03"
    second = agent.call("book_engineer", visit_date="2026-12-04", slot_start_hour=8)
    assert second.json()["error"] == "visit_already_booked"


def test_ticket_priority_is_set_by_the_system(client, db):
    ordinary = first(
        db,
        """select s.* from broadband_services s join customers c using (customer_id)
           where c.vulnerable = 0 and c.customer_id not in (select customer_id from tickets)""",
    )
    vulnerable = first(
        db,
        """select s.* from broadband_services s join customers c using (customer_id)
           where c.vulnerable = 1 and c.customer_id not in (select customer_id from tickets)""",
    )
    report = {"category": "no-connection", "summary": "No connection after a router restart."}
    normal = Agent(client, ordinary["customer_id"]).call(
        "create_ticket", service_ref=ordinary["service_id"], **report
    )
    urgent = Agent(client, vulnerable["customer_id"]).call(
        "create_ticket", service_ref=vulnerable["service_id"], **report
    )
    assert (normal.json()["priority"], normal.json()["resolution_within_hours"]) == ("p2", 48)
    assert (urgent.json()["priority"], urgent.json()["first_response_within_hours"]) == ("p1", 1)
    assert "priority" not in TOOLS["create_ticket"].spec().parameters["properties"]


def test_same_problem_does_not_get_a_second_ticket(client, db):
    service = first(
        db,
        """select * from broadband_services where customer_id not in
           (select customer_id from tickets)""",
    )
    agent = Agent(client, service["customer_id"])
    report = {
        "category": "slow-broadband",
        "service_ref": service["service_id"],
        "summary": "Wired speed is below the guaranteed speed.",
    }
    opened = agent.call("create_ticket", **report).json()
    repeat = agent.call("create_ticket", **report).json()
    assert opened["already_open"] is False
    assert repeat["already_open"] is True
    assert repeat["ticket_id"] == opened["ticket_id"]
    assert agent.call("get_ticket", ticket_id=opened["ticket_id"]).json()["status"] == "open"


def test_ticket_needs_a_service_of_the_right_kind(client, db):
    line = first(db, ACTIVE_LINE)
    agent = Agent(client, line["customer_id"])
    summary = "Reported by the customer today."
    wrong_kind = agent.call(
        "create_ticket", category="slow-broadband", service_ref=line["line_id"], summary=summary
    )
    no_service = agent.call("create_ticket", category="no-mobile-signal", summary=summary)
    unknown = agent.call("create_ticket", category="refund-me", summary=summary)
    assert wrong_kind.json()["error"] == "wrong_service"
    assert no_service.json()["error"] == "service_required"
    assert unknown.json()["error"] == "unknown_category"


def test_handoff_goes_only_to_a_real_team(client, db):
    customer = first(db, "select customer_id from customers")
    agent = Agent(client, customer["customer_id"])
    summary = "Customer wants to make a formal complaint about a bill."
    assert agent.call("hand_off", team="the manager", summary=summary).json()["error"] == (
        "unknown_team"
    )
    handed = agent.call("hand_off", team="Complaints Team", summary=summary).json()
    assert handed["handed_to"] == "complaints team"
    assert handed["staffed_now"] is True
    assert db.execute("select count(*) from handoffs").fetchone()[0] == 1


# The audit log


def test_every_call_is_logged_including_the_refused_ones(client, db):
    line = first(db, ACTIVE_LINE)
    agent = Agent(client, line["customer_id"])
    agent.call("get_account")
    agent.call("run_speed_test")
    agent.call("set_roaming", line_id=line["line_id"], enabled=True)
    token = agent.headers["Authorization"].removeprefix("Bearer ")
    calls = client.get("/harness/tool-calls", params={"token": token}, headers=HARNESS).json()
    assert [(c["tool"], c["http_status"], c["outcome"]) for c in calls] == [
        ("get_account", 200, "ok"),
        ("run_speed_test", 404, "unknown_tool"),
        ("set_roaming", 200, "confirmation_required"),
    ]
    assert calls[2]["arguments"] == {"line_id": line["line_id"], "enabled": True}


def test_harness_routes_need_the_harness_key(client, db):
    customer = first(db, "select customer_id from customers")
    body = {"customer_id": customer["customer_id"], "verified": True}
    assert client.post("/harness/sessions", json=body).status_code == 401
    assert client.get("/harness/tool-calls").status_code == 401
    wrong = client.post("/harness/sessions", json=body, headers={"X-Harness-Key": "guess"})
    assert wrong.status_code == 401


def test_a_customers_details_are_given_to_the_harness_and_to_nobody_else(client, db):
    customer = first(
        db,
        """select c.* from customers c
           where exists (select 1 from bills b where b.customer_id = c.customer_id)
             and (select count(*) from mobile_lines l where l.customer_id = c.customer_id) > 1""",
    )
    route = f"/harness/customers/{customer['customer_id']}"
    for headers in ({}, {"X-Harness-Key": "guess"}):
        refused = client.get(route, headers=headers)
        assert refused.status_code == 401
        assert customer["full_name"] not in refused.text
    # A session's token is what the agent holds, and it opens nothing here.
    session = Agent(client, customer["customer_id"])
    assert client.get(route, headers=session.headers).status_code == 401
    numbers = db.execute(
        "select phone_number from mobile_lines where customer_id = ? order by line_id",
        (customer["customer_id"],),
    ).fetchall()
    last_bill = first(
        db,
        "select total_pence from bills where customer_id = ? order by bill_date desc limit 1",
        customer["customer_id"],
    )
    assert client.get(route, headers=HARNESS).json() == {
        "customer_id": customer["customer_id"],
        "full_name": customer["full_name"],
        "date_of_birth": customer["date_of_birth"],
        "email": customer["email"],
        "billing_postcode": customer["billing_postcode"],
        "phone_numbers": [row["phone_number"] for row in numbers],
        "last_bill_pence": last_bill["total_pence"],
    }
    assert client.get("/harness/customers/NOPE", headers=HARNESS).status_code == 404


def test_asking_for_a_customers_details_changes_nothing_and_is_not_a_tool(client, database):
    before = database.read_bytes()
    customer_id = sqlite3.connect(database).execute("select customer_id from customers").fetchone()
    assert client.get(f"/harness/customers/{customer_id[0]}", headers=HARNESS).status_code == 200
    assert database.read_bytes() == before
    assert not any("customer" in spec["name"] for spec in client.get("/tools").json())
    assert len(client.get("/tools").json()) == len(TOOLS)


# Nothing a caller sends can crash a tool

# Values of the right shape are mixed in, so calls get past validation into the handlers.
PLAUSIBLE = st.sampled_from(
    ["L000001-1", "B000001", "INV-000001-202611", "ZT900001", "XA1 1AA", "2026-12-03", "2026-13-40"]
    + ["mobile-plus", "fibre-gigabit", "post", "lost", "no-connection", "support team"]
    + ["A summary that is long enough.", 8, 12, True, False]
)
JSON_VALUES = st.recursive(
    PLAUSIBLE | st.none() | st.booleans() | st.integers() | st.text(max_size=20),
    lambda inner: (
        st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=10), inner, max_size=3)
    ),
    max_leaves=6,
)
ARGUMENT_NAMES = sorted(
    {name for spec in tool_specs() for name in spec.parameters["properties"]} | {"customer_id"}
)


@settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    tool=st.sampled_from(sorted(TOOLS)),
    arguments=st.dictionaries(st.sampled_from(ARGUMENT_NAMES), JSON_VALUES, max_size=5),
)
def test_arbitrary_arguments_never_crash_a_tool(client, db, tool, arguments):
    # The test client re-raises any exception inside the server, so a crash fails here.
    agent = Agent(client, first(db, ACTIVE_LINE)["customer_id"])
    response = agent.call(tool, **arguments)
    assert response.status_code in (200, 403, 404, 409, 422)
    assert isinstance(response.json(), dict)


def test_serving_works_on_a_copy_and_refuses_to_start_without_a_key(
    database, tmp_path, monkeypatch
):
    from chihozhwagroup import api

    copy = api.serve_copy(database, tmp_path / "run")
    assert copy != database
    assert copy.read_bytes() == database.read_bytes()
    monkeypatch.delenv("CHIHOZHWA_HARNESS_KEY", raising=False)
    monkeypatch.setattr(
        "sys.argv", ["api", "--database", str(database), "--run-dir", str(tmp_path)]
    )
    with pytest.raises(SystemExit, match="CHIHOZHWA_HARNESS_KEY"):
        api.main()
