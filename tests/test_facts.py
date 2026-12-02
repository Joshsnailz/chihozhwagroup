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
    assert len(mobile.atoms()) == 125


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
    # Holds for the plans on sale with a minimum term. Withdrawn plans and one-month
    # plans are priced on other grounds.
    def data(plan):
        return float("inf") if plan.data_gb == "unlimited" else plan.data_gb

    on_sale = [p for p in mobile.plans if p.open_to_new_customers and p.contract_months > 1]
    plans = sorted(on_sale, key=lambda plan: plan.monthly_price_pence)
    assert len(plans) == 4
    for cheaper, dearer in itertools.pairwise(plans):
        assert data(dearer) >= data(cheaper)
        assert set(dearer.included_roaming_zones) >= set(cheaper.included_roaming_zones)


def test_one_month_plan_costs_more_than_the_same_data_on_a_contract(mobile):
    plans = {plan.id: plan for plan in mobile.plans}
    assert plans["mobile-flex"].data_gb == plans["mobile-core"].data_gb
    assert plans["mobile-flex"].monthly_price_pence > plans["mobile-core"].monthly_price_pence
    assert (
        plans["mobile-flex-unlimited"].monthly_price_pence
        > plans["mobile-unlimited"].monthly_price_pence
    )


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


def test_instalments_must_add_up_to_the_price():
    raw_devices = yaml.safe_load((FACTS / "devices.yaml").read_text(encoding="utf-8"))
    rejected(
        raw_devices,
        lambda f: f["devices"][0].update(monthly_instalment_pence=650),
        "do not add up",
    )


def test_5g_coverage_cannot_be_wider_than_4g():
    raw_coverage = yaml.safe_load((FACTS / "coverage.yaml").read_text(encoding="utf-8"))
    rejected(
        raw_coverage,
        lambda f: f["coverage_areas"][0].update(mobile_5g_percent=100),
        "cannot be wider than 4G",
    )


def test_promotion_cannot_end_before_it_starts():
    raw_promotions = yaml.safe_load((FACTS / "promotions.yaml").read_text(encoding="utf-8"))
    rejected(
        raw_promotions,
        lambda f: f["promotions"][0].update(ends_on="2026-01-01"),
        "ends before it starts",
    )


def test_channel_cannot_close_before_it_opens():
    raw_contact = yaml.safe_load((FACTS / "contact.yaml").read_text(encoding="utf-8"))
    rejected(
        raw_contact, lambda f: f["channels"][2].update(closes_hour=7), "closes before it opens"
    )


def test_country_cannot_be_in_two_call_rate_groups():
    raw_calls = yaml.safe_load((FACTS / "international.yaml").read_text(encoding="utf-8"))
    rejected(raw_calls, lambda f: f["call_rates"][1]["countries"].append("France"), "is in both")


def test_reference_to_a_plan_in_no_file_is_rejected(tmp_path, raw):
    promotion = {
        "id": "ghost",
        "name": "Ghost Offer",
        "applies_to": ["mobile-mega"],
        "monthly_discount_pence": 100,
        "discount_months": 1,
        "starts_on": "2026-01-01",
        "ends_on": "2026-02-01",
        "new_customers_only": True,
    }
    (tmp_path / "mobile.yaml").write_text(yaml.safe_dump(raw))
    (tmp_path / "promotions.yaml").write_text(
        yaml.safe_dump(
            {
                "area": "promotions",
                "as_of": raw["as_of"],
                "currency": "GBP",
                "promotions": [promotion],
            }
        )
    )
    with pytest.raises(ValueError, match="unknown plan 'mobile-mega'"):
        load_all(tmp_path)


def test_same_entity_in_two_files_is_rejected(tmp_path, raw):
    (tmp_path / "mobile.yaml").write_text(yaml.safe_dump(raw))
    (tmp_path / "copy.yaml").write_text(yaml.safe_dump({**raw, "area": "copy"}))
    with pytest.raises(ValueError, match="is in both"):
        load_all(tmp_path)


# All areas together

ATOM_COUNTS = {
    "mobile": 125,
    "broadband": 108,
    "billing": 36,
    "outages": 25,
    "tickets": 25,
    "handoff": 34,
    "devices": 210,
    "coverage": 306,
    "promotions": 92,
    "contact": 51,
    "international": 55,
    "sim": 90,
    "account": 42,
}

TEAMS = {
    "support team",
    "security team",
    "complaints team",
    "customer care team",
    "account team",
}
# The tools a procedure may name. The mock API has to provide each of them.
AGENT_TOOLS = {
    "check_outage",
    "run_line_test",
    "create_ticket",
    "book_engineer",
    "get_line_details",
    "set_roaming",
    "refresh_network_connection",
    "block_sim",
    "order_replacement_sim",
}


@pytest.fixture(scope="module")
def areas() -> dict[str, Facts]:
    return {facts.area: facts for facts in load_all(FACTS)}


def test_every_area_loads(areas):
    assert set(areas) == set(ATOM_COUNTS)


def test_total_number_of_atoms(areas):
    assert sum(len(facts.atoms()) for facts in areas.values()) == 1199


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
        for facts in areas.values()
        for policy in facts.policies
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


def all_plans(areas) -> dict:
    return {plan.id: plan for plan in [*areas["mobile"].plans, *areas["broadband"].broadband_plans]}


def test_town_without_full_fibre_gets_a_part_fibre_plan(areas):
    plans = all_plans(areas)
    for town in areas["coverage"].coverage_areas:
        technology = plans[town.fastest_broadband_plan].technology
        assert technology == ("full_fibre" if town.full_fibre_available else "part_fibre")


def test_fastest_plan_in_a_town_is_on_sale(areas):
    plans = all_plans(areas)
    for town in areas["coverage"].coverage_areas:
        assert plans[town.fastest_broadband_plan].open_to_new_customers


def test_promotion_never_makes_a_plan_free(areas):
    plans = all_plans(areas)
    for promotion in areas["promotions"].promotions:
        for plan_id in promotion.applies_to:
            assert promotion.monthly_discount_pence < plans[plan_id].monthly_price_pence


def test_promotions_include_ended_running_and_future_ones(areas):
    today = areas["promotions"].as_of
    promotions = areas["promotions"].promotions
    assert [p for p in promotions if p.ends_on < today]
    assert [p for p in promotions if p.starts_on <= today <= p.ends_on]
    assert [p for p in promotions if p.starts_on > today]


def test_promotion_codes_are_unique(areas):
    codes = [p.code for p in areas["promotions"].promotions if p.code]
    assert len(codes) == len(set(codes))


def test_5g_phone_is_never_cheaper_than_the_same_brands_4g_phone(areas):
    devices = areas["devices"].devices
    for brand in {device.brand for device in devices}:
        own = [device for device in devices if device.brand == brand]
        cheapest_5g = min(d.upfront_price_pence for d in own if d.network == "5G")
        assert all(d.upfront_price_pence < cheapest_5g for d in own if d.network == "4G")


def test_people_channels_keep_the_staffed_hours(areas):
    hours = next(p for p in areas["handoff"].policies if p.id == "staffed-hours").parameters
    channels = {channel.id: channel for channel in areas["contact"].channels}
    for name in ("support-phone", "live-chat"):
        assert channels[name].opens_hour == hours["opens_hour"]
        assert channels[name].closes_hour == hours["closes_hour"]
        assert channels[name].days == hours["staffed_days"]


def test_assistants_are_always_open_and_not_people(areas):
    for channel in areas["contact"].channels:
        if not channel.staffed_by_people:
            assert (channel.opens_hour, channel.closes_hour, channel.days) == (0, 24, "every day")


def test_calls_abroad_are_included_only_in_the_top_plan(areas):
    for rate in areas["international"].call_rates:
        assert set(rate.included_in_plans) <= {"mobile-unlimited"}


def test_unlisted_country_costs_more_than_any_listed_one(areas):
    unlisted = next(
        p for p in areas["international"].policies if p.id == "unlisted-countries"
    ).parameters
    for rate in areas["international"].call_rates:
        assert rate.pence_per_minute < unlisted["pence_per_minute"]
        assert rate.pence_per_text < unlisted["pence_per_text"]


def test_broadband_extras_are_only_for_real_broadband_plans(areas):
    broadband = {plan.id for plan in areas["broadband"].broadband_plans}
    for extra in areas["broadband"].extras:
        assert set(extra.available_with) <= broadband
