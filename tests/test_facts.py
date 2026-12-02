"""The facts schema rejects bad facts, and the mobile facts file is consistent."""

import copy
import itertools
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from chihozhwagroup.facts import Facts, load_facts

MOBILE = Path(__file__).parent.parent / "facts" / "mobile.yaml"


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
