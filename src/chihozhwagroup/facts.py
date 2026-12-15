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
Percent = Annotated[int, Field(ge=0, le=100)]
Scalar = bool | int | str
Actor = Literal["agent", "customer", "automatic"]
Value = Scalar | list[str]

# Fields that label or explain an entity. They are not checkable values, so they are
# not atoms.
DESCRIPTIVE_FIELDS = frozenset(
    {
        "id",
        "name",
        "statement",
        "charged_when",
        "symptom",
        "used_for",
        "changes",
        "parameters",
        "steps",
    }
)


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

    def nested_values(self) -> dict[str, Value]:
        """Checkable values that are not plain fields. Empty for most kinds."""
        return {}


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
    actioned_by: Actor
    parameters: dict[str, Scalar] = Field(min_length=1)

    def nested_values(self) -> dict[str, Value]:
        return dict(self.parameters)


class BroadbandPlan(Entity):
    monthly_price_pence: Pence
    download_mbps: int = Field(gt=0)
    upload_mbps: int = Field(gt=0)
    guaranteed_download_mbps: int = Field(gt=0)
    technology: Literal["part_fibre", "full_fibre"]
    contract_months: Literal[1, 12, 18, 24]
    setup_fee_pence: Pence
    open_to_new_customers: bool

    @model_validator(mode="after")
    def guarantee_is_below_the_headline_speed(self) -> BroadbandPlan:
        if self.guaranteed_download_mbps >= self.download_mbps:
            raise ValueError(f"{self.id}: the guaranteed speed must be below the headline speed")
        return self


class Step(Strict):
    """One step of a procedure. A step done by an agent may name the tool it uses."""

    id: Identifier
    instruction: str
    actioned_by: Literal["agent", "customer"]
    tool: Annotated[str, Field(pattern=r"^[a-z]+(_[a-z]+)*$")] | None = None

    @model_validator(mode="after")
    def only_an_agent_uses_a_tool(self) -> Step:
        if self.tool is not None and self.actioned_by != "agent":
            raise ValueError(f"{self.id}: a customer's step cannot use an agent's tool")
        return self


class Procedure(Entity):
    """An ordered way of handling one symptom. The order is itself a fact."""

    symptom: str
    steps: list[Step] = Field(min_length=2)

    @model_validator(mode="after")
    def step_ids_are_unique(self) -> Procedure:
        ids = [step.id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{self.id}: two steps share an id")
        return self

    def nested_values(self) -> dict[str, Value]:
        values: dict[str, Value] = {"step_order": [step.id for step in self.steps]}
        for step in self.steps:
            values[f"{step.id}.actioned_by"] = step.actioned_by
            if step.tool is not None:
                values[f"{step.id}.tool"] = step.tool
        return values


class TicketPriority(Entity):
    used_for: str
    first_response_hours: int = Field(gt=0)
    resolution_hours: int = Field(gt=0)

    @model_validator(mode="after")
    def response_comes_before_resolution(self) -> TicketPriority:
        if self.first_response_hours >= self.resolution_hours:
            raise ValueError(f"{self.id}: the first response must come before the resolution")
        return self


class Device(Entity):
    """A phone sold with a plan. Instalments are interest free, so they add up to the price."""

    brand: str
    upfront_price_pence: Pence
    monthly_instalment_pence: Pence
    instalment_months: Literal[24, 36]
    network: Literal["4G", "5G"]
    storage_gb: Literal[64, 128, 256, 512]
    esim_supported: bool
    warranty_months: Literal[12, 24]
    in_stock: bool

    @model_validator(mode="after")
    def instalments_add_up_to_the_price(self) -> Device:
        if self.monthly_instalment_pence * self.instalment_months != self.upfront_price_pence:
            raise ValueError(f"{self.id}: the instalments do not add up to the upfront price")
        return self


class CoverageArea(Entity):
    """What can be had in one town. Percentages are of outdoor locations in the town."""

    region: str
    mobile_4g_percent: Percent
    mobile_5g_percent: Percent
    full_fibre_available: bool
    fastest_broadband_plan: Identifier

    @model_validator(mode="after")
    def coverage_5g_is_within_4g(self) -> CoverageArea:
        if self.mobile_5g_percent > self.mobile_4g_percent:
            raise ValueError(f"{self.id}: 5G coverage cannot be wider than 4G coverage")
        return self


class Promotion(Entity):
    """A discount with a start and an end. One that has ended is still a fact."""

    applies_to: list[Identifier] = Field(min_length=1)
    monthly_discount_pence: Pence
    discount_months: int = Field(gt=0)
    starts_on: dt.date
    ends_on: dt.date
    new_customers_only: bool
    code: Annotated[str, Field(pattern=r"^[A-Z0-9]+$")] | None = None

    @model_validator(mode="after")
    def ends_after_it_starts(self) -> Promotion:
        if self.ends_on < self.starts_on:
            raise ValueError(f"{self.id}: the promotion ends before it starts")
        return self


class Channel(Entity):
    """A way of reaching the company. Hours are on a 24-hour clock, and 0 to 24 is all day."""

    used_for: str
    opens_hour: Annotated[int, Field(ge=0, le=23)]
    closes_hour: Annotated[int, Field(ge=1, le=24)]
    days: Literal["every day", "Monday to Saturday", "Monday to Friday"]
    staffed_by_people: bool

    @model_validator(mode="after")
    def closes_after_it_opens(self) -> Channel:
        if self.closes_hour <= self.opens_hour:
            raise ValueError(f"{self.id}: the channel closes before it opens")
        return self


class CallRate(Entity):
    """The price of calling or texting a group of countries from the UK."""

    countries: list[str] = Field(min_length=1)
    pence_per_minute: Pence
    pence_per_text: Pence
    included_in_plans: list[Identifier]


class Extra(Entity):
    """Something added to a broadband plan for a monthly price."""

    monthly_price_pence: Pence
    setup_fee_pence: Pence
    minimum_months: Literal[1, 12]
    available_with: list[Identifier] = Field(min_length=1)


class Atom(Strict):
    """One checkable value."""

    id: str
    value: Value


KINDS = {
    "roaming_zones": "roaming-zone",
    "plans": "plan",
    "add_ons": "add-on",
    "broadband_plans": "broadband-plan",
    "fees": "fee",
    "policies": "policy",
    "procedures": "procedure",
    "ticket_priorities": "ticket-priority",
    "devices": "device",
    "coverage_areas": "coverage-area",
    "promotions": "promotion",
    "channels": "channel",
    "call_rates": "call-rate",
    "extras": "extra",
}

# Fields that name plans. A plan may be defined in another area's file, so these are
# checked when all the files are loaded together.
PLAN_REFERENCES = {
    "coverage-area": "fastest_broadband_plan",
    "promotion": "applies_to",
    "call-rate": "included_in_plans",
    "extra": "available_with",
}


class Facts(Strict):
    area: Identifier
    as_of: dt.date
    currency: Literal["GBP"]
    roaming_zones: list[RoamingZone] = []
    plans: list[Plan] = []
    add_ons: list[AddOn] = []
    broadband_plans: list[BroadbandPlan] = []
    fees: list[Fee] = []
    policies: list[Policy] = []
    procedures: list[Procedure] = []
    ticket_priorities: list[TicketPriority] = []
    devices: list[Device] = []
    coverage_areas: list[CoverageArea] = []
    promotions: list[Promotion] = []
    channels: list[Channel] = []
    call_rates: list[CallRate] = []
    extras: list[Extra] = []

    def entities(self) -> list[tuple[str, Entity]]:
        """Every entity with its kind, in file order."""
        return [(kind, entity) for field, kind in KINDS.items() for entity in getattr(self, field)]

    def atoms(self) -> list[Atom]:
        found = []
        for kind, entity in self.entities():
            values: dict[str, Any] = entity.model_dump(mode="json", exclude=set(DESCRIPTIVE_FIELDS))
            values.update(entity.nested_values())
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
    def each_country_is_in_one_group(self) -> Facts:
        for groups in (self.roaming_zones, self.call_rates):
            home: dict[str, str] = {}
            for group in groups:
                for country in group.countries:
                    if country in home:
                        raise ValueError(f"{country} is in both {home[country]} and {group.id}")
                    home[country] = group.id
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


def load_all(directory: Path) -> list[Facts]:
    """Every area's facts, checked against each other."""
    areas = [load_facts(path) for path in sorted(directory.glob("*.yaml"))]
    if not areas:
        raise ValueError(f"No facts files in {directory}")
    names = [facts.area for facts in areas]
    if len(names) != len(set(names)):
        raise ValueError("Two facts files describe the same area")
    if len({facts.as_of for facts in areas}) != 1:
        raise ValueError("The facts files are dated differently")
    owner: dict[tuple[str, str], str] = {}
    for facts in areas:
        for kind, entity in facts.entities():
            if (kind, entity.id) in owner:
                raise ValueError(
                    f"The {kind} {entity.id!r} is in both {owner[kind, entity.id]} and {facts.area}"
                )
            owner[kind, entity.id] = facts.area
    for facts in areas:
        for kind, entity in facts.entities():
            named = getattr(entity, PLAN_REFERENCES.get(kind, ""), [])
            for plan_id in [named] if isinstance(named, str) else named:
                if ("plan", plan_id) not in owner and ("broadband-plan", plan_id) not in owner:
                    raise ValueError(f"{entity.id}: unknown plan {plan_id!r}")
    return areas


def today_of(areas: list[Any]) -> dt.date:
    """The day the mock world is on: the date every facts file is as of. They have to
    agree, since the instructions give the agent one date."""
    dates = {facts.as_of for facts in areas}
    if len(dates) != 1:
        raise SystemExit(f"The facts files are as of different days: {sorted(dates)}.")
    return dates.pop()
