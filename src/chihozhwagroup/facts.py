"""The facts file: the single source of truth for what is true at Chihozhwa Group.

Knowledge-base documents, mock customer data and answer keys are all generated from
these facts, so an answer can be checked by code against a fact.

Two ideas carry the design:

1. An atom is one checkable value with a stable id, such as
   `plan.mobile-core.monthly_price_pence`. Documents list the atoms they state, and
   answer keys cite the atoms they rest on.
2. A change records an earlier value of a field. Out-of-date documents are written from
   changes, so every planted contradiction has a recorded correct answer.
"""

import datetime as dt
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
Pence = Annotated[int, Field(ge=0)]
Scalar = bool | int | str
Value = Scalar | list[str]

# Fields that label or explain an entity. They are not checkable values, so they are
# not atoms.
DESCRIPTIVE_FIELDS = frozenset({"id", "name", "statement", "charged_when", "changes", "parameters"})


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Change(Strict):
    """An earlier value of one field, and the date it stopped being true."""

    field: str
    previous_value: Value
    changed_on: dt.date
    reason: str


class Entity(Strict):
    id: Identifier
    name: str
    changes: list[Change] = []

    @model_validator(mode="after")
    def changes_refer_to_real_fields(self) -> Entity:
        for change in self.changes:
            if change.field in DESCRIPTIVE_FIELDS or change.field not in type(self).model_fields:
                raise ValueError(f"{self.id}: a change names the unknown field {change.field!r}")
            if change.previous_value == getattr(self, change.field):
                raise ValueError(f"{self.id}: the change to {change.field} changes nothing")
        return self


class RoamingZone(Entity):
    countries: list[str] = Field(min_length=1)
    daily_rate_pence: Pence
    fair_use_data_gb: int = Field(gt=0)


class Plan(Entity):
    monthly_price_pence: Pence
    data_gb: Annotated[int, Field(gt=0)] | Literal["unlimited"]
    contract_months: Literal[1, 12, 24]
    network: Literal["4G", "5G"]
    included_roaming_zones: list[Identifier]
    open_to_new_customers: bool


class AddOn(Entity):
    price_pence: Pence
    billing: Literal["one_off", "monthly"]
    data_gb: Annotated[int, Field(gt=0)] | None = None
    roaming_zone: Identifier | None = None
    valid_days: Annotated[int, Field(gt=0)] | None = None
    eligible_plans: list[Identifier] = Field(min_length=1)

    @model_validator(mode="after")
    def gives_one_thing(self) -> AddOn:
        if (self.data_gb is None) == (self.roaming_zone is None):
            raise ValueError(f"{self.id}: an add-on gives either data or roaming in one zone")
        return self


class Fee(Entity):
    amount_pence: Pence
    charged_when: str


class Policy(Entity):
    """A rule. The statement is the wording, and the parameters are its checkable values.

    `actioned_by` says who can carry the rule out: a support agent, the customer on
    their own device, or the company's systems with nobody asking.
    """

    statement: str
    actioned_by: Literal["agent", "customer", "automatic"]
    parameters: dict[str, Scalar] = Field(min_length=1)


class Atom(Strict):
    """One checkable value."""

    id: str
    value: Value


KINDS = {
    "roaming_zones": "roaming-zone",
    "plans": "plan",
    "add_ons": "add-on",
    "fees": "fee",
    "policies": "policy",
}


class Facts(Strict):
    area: Identifier
    as_of: dt.date
    currency: Literal["GBP"]
    roaming_zones: list[RoamingZone] = []
    plans: list[Plan] = []
    add_ons: list[AddOn] = []
    fees: list[Fee] = []
    policies: list[Policy] = []

    def entities(self) -> list[tuple[str, Entity]]:
        """Every entity with its kind, in file order."""
        return [(kind, entity) for field, kind in KINDS.items() for entity in getattr(self, field)]

    def atoms(self) -> list[Atom]:
        found = []
        for kind, entity in self.entities():
            values: dict[str, Any] = entity.model_dump(exclude=set(DESCRIPTIVE_FIELDS))
            values.update(getattr(entity, "parameters", {}))
            found += [
                Atom(id=f"{kind}.{entity.id}.{field}", value=value)
                for field, value in values.items()
                if value is not None
            ]
        return found

    @model_validator(mode="after")
    def ids_are_unique_within_a_kind(self) -> Facts:
        seen: set[tuple[str, str]] = set()
        for kind, entity in self.entities():
            if (kind, entity.id) in seen:
                raise ValueError(f"Two {kind} entries share the id {entity.id!r}")
            seen.add((kind, entity.id))
        return self

    @model_validator(mode="after")
    def references_resolve(self) -> Facts:
        zones = {zone.id for zone in self.roaming_zones}
        plans = {plan.id for plan in self.plans}
        for plan in self.plans:
            for zone in plan.included_roaming_zones:
                if zone not in zones:
                    raise ValueError(f"{plan.id}: unknown roaming zone {zone!r}")
        for add_on in self.add_ons:
            if add_on.roaming_zone is not None and add_on.roaming_zone not in zones:
                raise ValueError(f"{add_on.id}: unknown roaming zone {add_on.roaming_zone!r}")
            for plan_id in add_on.eligible_plans:
                if plan_id not in plans:
                    raise ValueError(f"{add_on.id}: unknown plan {plan_id!r}")
        return self

    @model_validator(mode="after")
    def each_country_is_in_one_zone(self) -> Facts:
        home: dict[str, str] = {}
        for zone in self.roaming_zones:
            for country in zone.countries:
                if country in home:
                    raise ValueError(f"{country} is in both {home[country]} and {zone.id}")
                home[country] = zone.id
        return self

    @model_validator(mode="after")
    def changes_are_in_the_past(self) -> Facts:
        for _, entity in self.entities():
            for change in entity.changes:
                if change.changed_on > self.as_of:
                    raise ValueError(f"{entity.id}: a change is dated after {self.as_of}")
        return self


def load_facts(path: Path) -> Facts:
    return Facts.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
