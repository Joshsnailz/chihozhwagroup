"""The facts schema rejects bad facts, and the facts files are consistent."""

import copy
import itertools
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from chihozhwagroup.facts import Facts, load_all, load_facts

FACTS = Path(__file__).parent.parent / "facts"
MOBILE = FACTS / "mobile.yaml"


@pytest.fixture(scope="module")
def raw() -> dict:
    return yaml.safe_load(MOBILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def mobile() -> Facts:
    return load_facts(MOBILE)


def rejected(raw: dict, edit, message: str) -> None:
    broken = copy.deepcopy(raw)
    edit(broken)
    with pytest.raises(ValidationError, match=message):
        Facts.model_validate(broken)


# The schema


def test_misspelt_field_is_rejected(raw):
    rejected(raw, lambda f: f["plans"][0].update(montly_price_pence=900), "Extra inputs")


def test_price_must_be_whole_pence(raw):
    rejected(raw, lambda f: f["plans"][0].update(monthly_price_pence=9.5), "monthly_price_pence")


def test_duplicate_id_is_rejected(raw):
    rejected(raw, lambda f: f["plans"].append(f["plans"][0]), "share the id")


def test_plan_cannot_include_an_unknown_zone(raw):
    rejected(
        raw,
        lambda f: f["plans"][0].update(included_roaming_zones=["zone-z"]),
        "unknown roaming zone",
    )


def test_add_on_cannot_name_an_unknown_plan(raw):
    rejected(raw, lambda f: f["add_ons"][0].update(eligible_plans=["mobile-mega"]), "unknown plan")


def test_add_on_gives_data_or_roaming_not_both(raw):
    rejected(raw, lambda f: f["add_ons"][0].update(roaming_zone="zone-a"), "either data or roaming")


def test_country_cannot_be_in_two_zones(raw):
    rejected(raw, lambda f: f["roaming_zones"][1]["countries"].append("France"), "is in both")


def test_change_must_name_a_real_field(raw):
    rejected(raw, lambda f: f["plans"][0]["changes"][0].update(field="price"), "unknown field")


def test_change_must_change_something(raw):
    rejected(
        raw, lambda f: f["plans"][0]["changes"][0].update(previous_value=900), "changes nothing"
    )


def test_change_cannot_be_dated_in_the_future(raw):
    rejected(
        raw,
        lambda f: f["plans"][0]["changes"][0].update(changed_on="2027-01-01"),
        "dated after",
    )


# The mobile facts


def test_atoms_have_unique_ids(mobile):
    ids = [atom.id for atom in mobile.atoms()]
    assert len(ids) == len(set(ids))


def test_atom_count(mobile):
    # Changing the number of facts is deliberate, so it has to be changed here too.
    assert len(mobile.atoms()) == 76


def test_atoms_carry_the_values_in_the_file(mobile):
    atoms = {atom.id: atom.value for atom in mobile.atoms()}
    assert atoms["plan.mobile-core.monthly_price_pence"] == 1550
    assert atoms["plan.mobile-unlimited.data_gb"] == "unlimited"
    assert atoms["roaming-zone.zone-c.daily_rate_pence"] == 700
    assert atoms["policy.cooling-off.cooling_off_days"] == 14
    assert "Zimbabwe" in atoms["roaming-zone.zone-c.countries"]


def test_descriptions_are_not_atoms(mobile):
    assert not [atom.id for atom in mobile.atoms() if atom.id.endswith((".name", ".statement"))]


def test_every_price_change_matches_the_annual_rise(mobile):
    rise = next(p for p in mobile.policies if p.id == "annual-price-rise").parameters
    for plan in mobile.plans:
        for change in plan.changes:
            if change.field == "monthly_price_pence":
                assert plan.monthly_price_pence - change.previous_value == rise["increase_pence"]
                assert change.changed_on.strftime("%B") == rise["month"]


def test_dearer_plans_never_give_less(mobile):
    def data(plan):
        return float("inf") if plan.data_gb == "unlimited" else plan.data_gb

    plans = sorted(mobile.plans, key=lambda plan: plan.monthly_price_pence)
    for cheaper, dearer in itertools.pairwise(plans):
        assert data(dearer) >= data(cheaper)
        assert set(dearer.included_roaming_zones) >= set(cheaper.included_roaming_zones)


def test_fee_named_in_a_policy_exists(mobile):
    assert {"late-payment"} <= {fee.id for fee in mobile.fees}
    assert {"late-payment"} <= {policy.id for policy in mobile.policies}


def test_each_kind_of_actor_appears(mobile):
    assert {policy.actioned_by for policy in mobile.policies} == {"agent", "customer", "automatic"}


# The schema, for the kinds outside mobile


@pytest.fixture(scope="module")
def raw_broadband() -> dict:
    return yaml.safe_load((FACTS / "broadband.yaml").read_text(encoding="utf-8"))


def test_guaranteed_speed_must_be_below_the_headline_speed(raw_broadband):
    rejected(
        raw_broadband,
        lambda f: f["broadband_plans"][0].update(guaranteed_download_mbps=50),
        "below the headline speed",
    )


def test_customer_step_cannot_use_an_agent_tool(raw_broadband):
    rejected(
        raw_broadband,
        lambda f: f["procedures"][0]["steps"][1].update(tool="run_line_test"),
        "cannot use an agent's tool",
    )


def test_procedure_steps_need_distinct_ids(raw_broadband):
    rejected(
        raw_broadband,
        lambda f: f["procedures"][0]["steps"].append(f["procedures"][0]["steps"][0]),
        "two steps share an id",
    )


def test_ticket_response_must_come_before_resolution():
    raw_tickets = yaml.safe_load((FACTS / "tickets.yaml").read_text(encoding="utf-8"))
    rejected(
        raw_tickets,
        lambda f: f["ticket_priorities"][0].update(first_response_hours=24),
        "before the resolution",
    )


def test_same_entity_in_two_files_is_rejected(tmp_path, raw):
    (tmp_path / "mobile.yaml").write_text(yaml.safe_dump(raw))
    (tmp_path / "copy.yaml").write_text(yaml.safe_dump({**raw, "area": "copy"}))
    with pytest.raises(ValueError, match="is in both"):
        load_all(tmp_path)


# All areas together

ATOM_COUNTS = {
    "mobile": 76,
    "broadband": 84,
    "billing": 35,
    "outages": 25,
    "tickets": 25,
    "handoff": 34,
}

TEAMS = {
    "support team",
    "security team",
    "complaints team",
    "customer care team",
    "account team",
}
# The tools a procedure may name. The mock API has to provide each of them.
AGENT_TOOLS = {"check_outage", "run_line_test", "create_ticket", "book_engineer"}


@pytest.fixture(scope="module")
def areas() -> dict[str, Facts]:
    return {facts.area: facts for facts in load_all(FACTS)}


def test_every_area_loads(areas):
    assert set(areas) == {"mobile", "broadband", "billing", "outages", "tickets", "handoff"}


def test_atom_ids_are_unique_across_areas(areas):
    ids = [atom.id for facts in areas.values() for atom in facts.atoms()]
    assert len(ids) == len(set(ids))


def test_atom_count_by_area(areas):
    # Changing the number of facts is deliberate, so it has to be changed here too.
    assert {name: len(facts.atoms()) for name, facts in areas.items()} == ATOM_COUNTS


def test_every_plan_price_change_matches_the_annual_rise(areas):
    rise = next(p for p in areas["mobile"].policies if p.id == "annual-price-rise").parameters
    for plan in [*areas["mobile"].plans, *areas["broadband"].broadband_plans]:
        for change in plan.changes:
            if change.field == "monthly_price_pence":
                assert plan.monthly_price_pence - change.previous_value == rise["increase_pence"]


def test_faster_broadband_never_costs_less(areas):
    plans = sorted(areas["broadband"].broadband_plans, key=lambda plan: plan.download_mbps)
    for slower, faster in itertools.pairwise(plans):
        assert faster.monthly_price_pence > slower.monthly_price_pence
        assert faster.guaranteed_download_mbps > slower.guaranteed_download_mbps


def test_procedures_check_for_an_outage_before_asking_the_customer_to_act(areas):
    # The outage policy says no troubleshooting during an outage, so any procedure
    # that checks for one has to do it first.
    for procedure in areas["broadband"].procedures:
        tools = [step.tool for step in procedure.steps]
        if "check_outage" in tools:
            assert tools[0] == "check_outage"


def test_procedures_only_name_known_tools(areas):
    named = {
        step.tool
        for facts in areas.values()
        for procedure in facts.procedures
        for step in procedure.steps
        if step.tool
    }
    assert named <= AGENT_TOOLS


def test_handoffs_go_to_known_teams(areas):
    targets = {
        policy.parameters["handed_to"]
        for policy in areas["handoff"].policies
        if "handed_to" in policy.parameters
    }
    assert targets <= TEAMS


def test_more_urgent_tickets_have_shorter_targets(areas):
    for urgent, less_urgent in itertools.pairwise(areas["tickets"].ticket_priorities):
        assert urgent.first_response_hours < less_urgent.first_response_hours
        assert urgent.resolution_hours < less_urgent.resolution_hours


def test_visit_notice_is_the_same_for_customer_and_company(areas):
    customer = next(p for p in areas["broadband"].policies if p.id == "engineer-visit-changes")
    company = next(p for p in areas["outages"].policies if p.id == "missed-appointment-by-company")
    assert (
        customer.parameters["free_change_until_hours_before"]
        == company.parameters["short_notice_hours"]
    )


def test_agent_refund_limit_covers_every_fee(areas):
    limit = next(p for p in areas["billing"].policies if p.id == "refunds").parameters
    fees = [fee for facts in areas.values() for fee in facts.fees]
    assert all(fee.amount_pence <= limit["agent_approval_limit_pence"] for fee in fees)
