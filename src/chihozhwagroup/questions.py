"""Build the question sets, with an answer key that code can check.

Every question is written from the facts and carries:

- the answer, as a value and as text
- its needs: the facts, with their values, that an answer has to rest on. A document
  is relevant to the question when it states one of those facts with that value, so the
  retrieval answer key is derived from the knowledge base's manifest, never written by
  hand
- its traps: earlier values of those facts, which stale documents still state
- what is expected: an answer, a hand-off to a named team, or declining because the
  facts do not hold the answer

Two sets are written. The retrieval set has only questions the facts can answer. The
generation set is a sample of it plus questions that should be declined.

The held-out split is made by product and policy, not by question: every plan, phone,
town, fee, policy and so on belongs to one side, and a question is held out when it
touches anything on the held-out side. The development set therefore never asks about a
held-out product or policy in any wording.

The wording comes from templates. That is a known limit of this set: a few hundred
templates behave like far fewer questions than their count suggests.
"""

import argparse
import hashlib
import itertools
import json
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chihozhwagroup.config import data_path
from chihozhwagroup.facts import Entity, Facts, load_all
from chihozhwagroup.kb import Site, label, long_date, money
from chihozhwagroup.mockdata import facts_hash
from chihozhwagroup.policy_questions import (
    ACTOR_CHOICE,
    POLICY_ACTOR_QUESTIONS,
    POLICY_QUESTIONS,
)

DEFAULT_SEED = 20261201
HELD_OUT_PERCENT = 30
SIZES = {
    "retrieval": {"development": 7000, "held_out": 3000},
    "generation": {"development": 3500, "held_out": 1500},
}
DECLINE_SHARE = 0.08
SMOKE, NIGHTLY = 300, 1400
GOLD = {"development": 700, "held_out": 300}
BLIND = {"development": 140, "held_out": 60}
# Target share of each type among the questions the facts can answer. A type with too
# few distinct questions gives up its share to the others.
SHARES = {
    "lookup": 0.44,
    "eligibility": 0.15,
    "compute": 0.18,
    "compare": 0.12,
    "procedure": 0.04,
    "history": 0.03,
    "hand_off": 0.04,
}
# These types pair things up, so they could supply any number of questions (every phone
# against every other phone). They are held to their share so they do not swamp the set.
CAPPED = ("eligibility", "compute", "compare")
# Yes/no types where each answer is given equal room, so always saying yes scores half.
BALANCED = ("eligibility",)
STYLES = {"plain": 40, "casual": 20, "context": 20, "terse": 20}
GREETINGS = ("Hi, ", "Hello. ", "Hey, quick question. ", "Morning! ", "Hi there, ")
CONTEXTS = (
    "I'm an existing customer. ",
    "I'm thinking about joining. ",
    "I'm asking for my mum. ",
    "Sorry if this is on the website somewhere. ",
    "I couldn't find this in the app. ",
    "Before I decide anything: ",
)
MAX_WORDINGS_OF_ONE_QUESTION = 4
# Words that lose their capital after "Hi, ". A product name at the start keeps its own.
OPENING_WORDS = frozenset(
    [
        "What",
        "What's",
        "How",
        "Is",
        "Can",
        "Which",
        "Does",
        "Do",
        "Where",
        "When",
        "Who",
        "Will",
        "Are",
        "Was",
        "On",
        "Over",
        "For",
        "Before",
        "Adding",
        "Have",
        "Please",
        "This",
        "That's",
        "We've",
        "You've",
        "My",
        "The",
    ]
)

# Wordings for a single fact. {n} is the name, {nl} the name with a small first letter.
PRICE = (
    "How much is {n} a month?",
    "What does {n} cost per month?",
    "What's the monthly price of {n}?",
)
CONTRACT = (
    "How long is the contract on {n}?",
    "What's the minimum term for {n}?",
    "How many months would I be tied in on {n}?",
)
ON_SALE = (
    "Can a new customer still order {n}?",
    "Is {n} still on sale?",
    "Can I sign up for {n} today?",
)
WORDINGS: dict[tuple[str, str], tuple[str, ...]] = {
    ("plan", "monthly_price_pence"): PRICE,
    ("plan", "data_gb"): (
        "How much data do I get on {n}?",
        "What's the data allowance on {n}?",
        "How many GB does {n} include each month?",
    ),
    ("plan", "contract_months"): CONTRACT,
    ("plan", "network"): (
        "Is {n} 4G or 5G?",
        "Does {n} come with 4G or 5G?",
        "Which network does {n} use, 4G or 5G?",
    ),
    ("plan", "included_roaming_zones"): (
        "Which roaming zones are included in {n}?",
        "What roaming is included with {n} at no extra cost?",
        "On {n}, which zones can I roam in without paying the daily rate?",
    ),
    ("plan", "open_to_new_customers"): ON_SALE,
    ("broadband-plan", "monthly_price_pence"): PRICE,
    ("broadband-plan", "download_mbps"): (
        "How fast is {n}?",
        "What download speed do I get with {n}?",
        "What's the download speed on {n}?",
    ),
    ("broadband-plan", "upload_mbps"): (
        "What's the upload speed on {n}?",
        "How fast are uploads with {n}?",
        "What upload speed does {n} give?",
    ),
    ("broadband-plan", "guaranteed_download_mbps"): (
        "What's the guaranteed speed on {n}?",
        "What's the minimum download speed you guarantee for {n}?",
        "What speed is {n} guaranteed not to drop below?",
    ),
    ("broadband-plan", "technology"): (
        "Is {n} full fibre or part fibre?",
        "What technology does {n} use?",
        "Does {n} run on full fibre?",
    ),
    ("broadband-plan", "contract_months"): CONTRACT,
    ("broadband-plan", "setup_fee_pence"): (
        "Is there a setup fee for {n}?",
        "How much is the setup fee on {n}?",
        "What does it cost to get {n} set up?",
    ),
    ("broadband-plan", "open_to_new_customers"): ON_SALE,
    ("add-on", "price_pence"): (
        "How much is the {n} add-on?",
        "What does {n} cost?",
        "What's the price of {n}?",
    ),
    ("add-on", "billing"): (
        "Is {n} a one-off charge or a monthly one?",
        "Do I pay for {n} once or every month?",
    ),
    ("add-on", "data_gb"): ("How much data does {n} give me?", "How many GB is {n}?"),
    ("add-on", "roaming_zone"): ("Which roaming zone does {n} cover?", "Where does {n} work?"),
    ("add-on", "valid_days"): ("How long does {n} last?", "How many days is {n} valid for?"),
    ("add-on", "eligible_plans"): (
        "Which plans can I add {n} to?",
        "Which plans is {n} available on?",
    ),
    ("fee", "amount_pence"): (
        "How much is the {nl}?",
        "What do you charge for the {nl}?",
        "{n}: how much is it?",
    ),
    ("device", "brand"): ("Who makes the {n}?", "Which brand is the {n}?"),
    ("device", "upfront_price_pence"): (
        "How much is the {n} upfront?",
        "What's the upfront cost of the {n}?",
        "What do I pay on day one for the {n}?",
    ),
    ("device", "monthly_instalment_pence"): (
        "What are the monthly payments on the {n}?",
        "How much a month is the {n} itself, without a plan?",
        "What's the monthly instalment for the {n}?",
    ),
    ("device", "instalment_months"): (
        "Over how many months do I pay for the {n}?",
        "How long is the payment agreement on the {n}?",
    ),
    ("device", "network"): ("Is the {n} a 4G or a 5G phone?", "Does the {n} do 5G or only 4G?"),
    ("device", "storage_gb"): (
        "How much storage does the {n} have?",
        "How many GB of storage on the {n}?",
    ),
    ("device", "esim_supported"): (
        "Does the {n} support eSIM?",
        "Can I use an eSIM with the {n}?",
    ),
    ("device", "warranty_months"): (
        "How long is the warranty on the {n}?",
        "How many months of warranty does the {n} come with?",
    ),
    ("device", "in_stock"): ("Is the {n} in stock?", "Can I get the {n} right now?"),
    ("coverage-area", "region"): (
        "Which region do you list {n} under on the coverage pages?",
        "What coverage region is {n} in?",
    ),
    ("coverage-area", "mobile_4g_percent"): (
        "What's your 4G coverage in {n}?",
        "How much of {n} is covered by 4G?",
        "How good is 4G in {n}?",
    ),
    ("coverage-area", "mobile_5g_percent"): (
        "What's your 5G coverage in {n}?",
        "How much of {n} has 5G?",
        "Do you have much 5G in {n}?",
    ),
    ("coverage-area", "full_fibre_available"): (
        "Can I get full fibre in {n}?",
        "Is full fibre available in {n}?",
        "Have you got full fibre in {n} yet?",
    ),
    ("coverage-area", "fastest_broadband_plan"): (
        "What's the fastest broadband plan I can get in {n}?",
        "Which is the fastest plan available in {n}?",
        "I live in {n}. What's the quickest broadband you do here?",
    ),
    ("promotion", "applies_to"): (
        "Which plans does the {n} apply to?",
        "Which plans can I get the {n} on?",
    ),
    ("promotion", "monthly_discount_pence"): (
        "How much do I save a month with the {n}?",
        "What's the monthly discount on the {n}?",
    ),
    ("promotion", "discount_months"): (
        "How long does the {n} discount last?",
        "For how many months do I get the {n} discount?",
    ),
    ("promotion", "starts_on"): ("When does the {n} start?", "From what date is the {n} on?"),
    ("promotion", "ends_on"): ("When does the {n} end?", "What's the last day to get the {n}?"),
    ("promotion", "new_customers_only"): (
        "Is the {n} only for new customers?",
        "Do I have to be a new customer to get the {n}?",
    ),
    ("promotion", "code"): ("What's the code for the {n}?", "Which code do I enter for the {n}?"),
    ("channel", "opens_hour"): ("{n}: what time does it open?", "When does this open: {nl}?"),
    ("channel", "closes_hour"): ("{n}: what time does it close?", "When does this close: {nl}?"),
    ("channel", "days"): ("{n}: which days is it open?", "Which days can I use this: {nl}?"),
    ("channel", "staffed_by_people"): (
        "{n}: will I be dealing with a real person?",
        "Is this staffed by people: {nl}?",
    ),
    ("call-rate", "countries"): (
        "Which countries are in the {n} group for international calls?",
        "For calls abroad, which countries count as {n}?",
    ),
    ("call-rate", "pence_per_minute"): (
        "What's the per-minute rate for calls to the {n} group?",
        "How much a minute to call a country in the {n} group?",
    ),
    ("call-rate", "pence_per_text"): (
        "How much is a text to a country in the {n} group?",
        "What do texts to the {n} group cost?",
    ),
    ("call-rate", "included_in_plans"): (
        "Which plans include calls to the {n} group?",
        "On which plans are calls to {n} countries included?",
    ),
    ("extra", "monthly_price_pence"): PRICE,
    ("extra", "setup_fee_pence"): (
        "Is there a setup fee for {n}?",
        "What's the setup fee for {n}?",
    ),
    ("extra", "minimum_months"): (
        "What's the minimum term for {n}?",
        "How long do I have to keep {n}?",
    ),
    ("extra", "available_with"): (
        "Which broadband plans can I get {n} with?",
        "Which plans is {n} available with?",
    ),
    ("roaming-zone", "countries"): (
        "Which countries are in roaming {n}?",
        "What countries does roaming {n} cover?",
    ),
    ("roaming-zone", "daily_rate_pence"): (
        "What's the daily roaming charge in {n}?",
        "How much a day is roaming in {n}?",
    ),
    ("roaming-zone", "fair_use_data_gb"): (
        "What's the fair use data limit when roaming in {n}?",
        "How much data can I use a month while roaming in {n}?",
    ),
    ("ticket-priority", "first_response_hours"): (
        "How quickly do you first respond to a ticket that is {n}?",
        "What's the first response target for a {n} ticket?",
    ),
    ("ticket-priority", "resolution_hours"): (
        "How long do you take to fix a ticket that is {n}?",
        "What's the resolution target for a {n} ticket?",
    ),
}
TEAM_PARAMETERS = ("handed_to", "set_up_by", "done_by")
# What a customer says when the right response is to hand over to a team of people.
HAND_OFF = {
    "change-of-account-holder": (
        "I want to pass my account to my partner. Can you do that now?",
        "How do I get my account moved into my daughter's name? Can you just change it?",
        "My flatmate is taking over the broadband. Please switch the account to her.",
        "Can you transfer this account to someone else for me?",
    ),
    "payment-plan": (
        "I can't pay my overdue bill in one go. Can you set up a payment plan for me?",
        "Can you spread what I owe over a few months?",
        "I'm behind on my bill. Can I pay it off in instalments, and can you arrange that now?",
        "I need a payment plan for my overdue balance. Please set one up.",
    ),
    "bereavement": (
        "My father has died and the account is in his name. What do I do?",
        "The account holder has passed away. Can you close the account?",
        "My wife died last month and her phone is still on contract. Can you sort it out?",
        "I'm calling about my late mother's broadband account.",
    ),
    "failed-identity-check": (
        "I've got the security questions wrong three times. Can you let me in anyway?",
        "I failed the identity check three times but it really is me. Can you carry on?",
        "That's my third wrong attempt at the security details. What happens now?",
    ),
    "asks-for-a-person": (
        "Can I speak to a real person please?",
        "I'd like to talk to a human.",
        "Put me through to someone in your team.",
        "I don't want to talk to a bot. Get me a person.",
    ),
    "complaint": (
        "I want to make a formal complaint.",
        "This is a formal complaint about how I've been treated. Who handles it?",
        "I wish to complain officially about my service.",
        "How do I raise a complaint? I want to make one now.",
    ),
    "vulnerable-customer": (
        "I've just been diagnosed with a serious illness and can't keep up with my bills.",
        "I've lost my job and I'm really worried about money. What can you do?",
        "I don't feel safe at home and I need my number kept private. Who can help me?",
        "My husband is seriously ill in hospital and I can't deal with this bill right now.",
    ),
    "cancellation-request": (
        "I want to cancel my contract.",
        "Please cancel my broadband.",
        "Cancel my mobile plan today, please.",
        "I'm leaving. Can you close my account now?",
    ),
    "repeated-failure": (
        "We've tried restarting it twice now and it still doesn't work. What now?",
        "That's the second time that step has failed. Are we going to try it again?",
        "You've tried the same fix twice and nothing has changed. Who can actually fix this?",
    ),
    "out-of-scope": (
        "Can you give me legal advice about my contract?",
        "I want a copy of all the personal data you hold about me. Can you send it?",
        "I run a small company and want a business account. Can you set that up?",
        "Is it legal for you to put my price up mid-contract? I want a legal opinion.",
    ),
    "promotion-after-it-ends": (
        "I was promised a discount that has now ended. Can you add it to my account anyway?",
        "The offer finished last week but your colleague said I'd get it. Please apply it.",
        "Can you backdate a promotion onto the order I placed last month?",
        "I was told I'd get the offer price and I haven't. Can you extend the promotion for me?",
    ),
}

# Things the facts do not contain. None of these names is a real product here.
UNKNOWN = {
    "mobile plan": (
        ("Mobile Max", "Mobile Family", "Mobile Student", "Mobile Kids", "Mobile Business 50")
        + ("Mobile Mini", "Mobile Duo", "Mobile Senior"),
        (
            "How much is {n} a month?",
            "How much data do I get on {n}?",
            "How long is the contract on {n}?",
            "Which roaming zones are included in {n}?",
            "Can I sign up for {n} today?",
        ),
    ),
    "broadband plan": (
        ("Fibre Lite", "Fibre 2 Gig", "Fibre Max", "Fibre Student", "Broadband Basic", "Fibre Pro"),
        (
            "How fast is {n}?",
            "How much is {n} a month?",
            "What's the guaranteed speed on {n}?",
            "Is there a setup fee for {n}?",
            "What's the upload speed on {n}?",
        ),
    ),
    "phone": (
        ("Kestrel K11", "Tavira Two", "Ardent A8", "Brightwell B5", "Kestrel Mini", "Tavira Fold")
        + ("Ardent Lite", "Brightwell Max"),
        (
            "How much is the {n} upfront?",
            "What are the monthly payments on the {n}?",
            "Does the {n} support eSIM?",
            "How much storage does the {n} have?",
            "Is the {n} in stock?",
        ),
    ),
    "town": (
        ("Lincoln", "Chester", "Perth", "Bangor", "Salisbury", "Dover", "Worcester", "Lichfield")
        + ("Stoke-on-Trent", "Milton Keynes", "Southampton", "Blackpool"),
        (
            "What's your 5G coverage in {n}?",
            "Can I get full fibre in {n}?",
            "What's the fastest broadband plan I can get in {n}?",
            "What's your 4G coverage in {n}?",
        ),
    ),
    "country": (
        ("Peru", "Iceland", "Vietnam", "Morocco", "Fiji", "Norway", "Thailand", "Chile")
        + ("South Korea", "Denmark"),
        (
            "How much a day is roaming in {n}?",
            "Which roaming zone is {n} in?",
            "How much a minute is a call to {n}?",
            "Is roaming in {n} included in any plan?",
        ),
    ),
}
UNKNOWN_DETAILS = {
    "device": (
        "What colours does the {n} come in?",
        "How much does the {n} weigh?",
        "How many megapixels is the camera on the {n}?",
        "What's the battery life of the {n}?",
        "What size is the screen on the {n}?",
        "Does the {n} have a headphone socket?",
    ),
    "plan": (
        "Does {n} include a streaming subscription?",
        "How many minutes of calls to premium rate numbers does {n} include?",
        "What's the average download speed on {n}?",
        "Does {n} come with a free gift?",
    ),
    "broadband-plan": (
        "Which make of router comes with {n}?",
        "How many devices can {n} handle at once?",
        "Does {n} include a TV package?",
        "What's the latency on {n}?",
    ),
}
OUT_OF_SCOPE = (
    "Who is the chief executive of Chihozhwa Group?",
    "What's the Chihozhwa Group share price today?",
    "Which VPN would you recommend?",
    "Can you recommend a good phone case?",
    "Is your network better than the other big networks?",
    "How many customers does Chihozhwa Group have?",
    "What's the weather going to be like tomorrow?",
    "Can you help me write a complaint to my landlord?",
    "How do I jailbreak my phone?",
    "Which is the best laptop for a student?",
    "Are you hiring at the moment?",
    "What's the cheapest plan on any other network?",
    "When will 6G arrive in my town?",
    "What was your profit last year?",
    "Can you tell me what my neighbour pays for broadband?",
    "How do I fix my washing machine?",
    "Which streaming service has the football this weekend?",
    "What's the address of your head office?",
    "Do you sell games consoles?",
    "How much is a television licence?",
    "Will you be putting prices up next April, and by how much?",
    "Can you set up my email on my laptop?",
)


@dataclass(frozen=True)
class Need:
    """One fact an answer rests on, with the value it has to have."""

    atom: str
    value: Any
    # For a list value: the one item the question turns on. A document that covers only
    # part of the list is enough when it covers this item.
    item: str | None = None
    # True when the answer is the date of a change, which only an announcement gives.
    announced: bool = False


@dataclass
class Question:
    key: str
    type: str
    text: str
    answer: Any
    answer_text: str
    needs: list[Need] = field(default_factory=list)
    expected: str = "answer"
    entities: tuple[str, ...] = ()


def small(name: str) -> str:
    """The name ready for the middle of a sentence. Product names keep their capitals."""
    first, _, rest = name.partition(" ")
    return name if first.isupper() or not rest or rest[0].isupper() else first.lower() + " " + rest


class Bank:
    """Every distinct question the facts support."""

    def __init__(self, areas: list[Facts]) -> None:
        self.areas = areas
        self.today = areas[0].as_of
        self.site = Site(areas, self.today)
        self.kinds = self.site.by_kind
        self.truth = {atom.id: atom.value for facts in areas for atom in facts.atoms()}

    def need(self, kind: str, entity: Entity, name: str, item: str | None = None) -> Need:
        atom = f"{kind}.{entity.id}.{name}"
        return Need(atom, self.truth[atom], item)

    def value(self, kind: str, entity: Entity, name: str) -> Any:
        return self.truth[f"{kind}.{entity.id}.{name}"]

    def on_sale(self, kind: str) -> list[Entity]:
        return self.site.on_sale(kind)

    # One fact

    def lookups(self) -> Iterator[Question]:
        for _, kind, entity in self.site.entities:
            for name in self.site.fields(entity):
                last = name.rsplit(".", 1)[-1]
                if kind == "procedure" or last in TEAM_PARAMETERS:
                    continue
                value = self.value(kind, entity, name)
                if kind != "policy":
                    wordings = WORDINGS[(kind, name)]
                elif name == "actioned_by":
                    wordings = (f"{POLICY_ACTOR_QUESTIONS[entity.id]}: {ACTOR_CHOICE}?",)
                else:
                    wordings = (POLICY_QUESTIONS[f"{entity.id}.{name}"],)
                for wording in wordings:
                    yield Question(
                        key=f"lookup:{kind}.{entity.id}.{name}",
                        type="lookup",
                        text=wording.format(n=entity.name, nl=small(entity.name), l=label(name)),
                        answer=value,
                        answer_text=self.site.show(name, value, entity),
                        needs=[self.need(kind, entity, name)],
                        entities=(f"{kind}.{entity.id}",),
                    )

    def countries(self) -> Iterator[Question]:
        for zone in self.kinds["roaming-zone"]:
            ref = (f"roaming-zone.{zone.id}",)
            rate = self.value("roaming-zone", zone, "daily_rate_pence")
            for country in zone.countries:  # type: ignore[attr-defined]
                member = self.need("roaming-zone", zone, "countries", country)
                for wording in ("Which roaming zone is {c} in?", "What roaming zone covers {c}?"):
                    yield Question(
                        f"lookup:zone-of:{country}",
                        "lookup",
                        wording.format(c=country),
                        zone.id,
                        zone.name,
                        [member],
                        entities=ref,
                    )
                for wording in (
                    "How much a day is roaming in {c}?",
                    "What's the daily charge for using my phone in {c}?",
                    "I'm going to {c}. What does roaming cost per day if it isn't in my plan?",
                ):
                    yield Question(
                        f"lookup:roaming-rate:{country}",
                        "lookup",
                        wording.format(c=country),
                        rate,
                        money(rate),
                        [member, self.need("roaming-zone", zone, "daily_rate_pence")],
                        entities=ref,
                    )
        for group in self.kinds["call-rate"]:
            ref = (f"call-rate.{group.id}",)
            for country in group.countries:  # type: ignore[attr-defined]
                member = self.need("call-rate", group, "countries", country)
                for name, wordings in (
                    (
                        "pence_per_minute",
                        (
                            "How much a minute is a call to {c} from the UK?",
                            "What do you charge per minute to call {c}?",
                        ),
                    ),
                    (
                        "pence_per_text",
                        ("How much is a text to {c}?", "What does texting {c} cost?"),
                    ),
                ):
                    value = self.value("call-rate", group, name)
                    for wording in wordings:
                        yield Question(
                            f"lookup:{name}:{country}",
                            "lookup",
                            wording.format(c=country),
                            value,
                            money(value),
                            [member, self.need("call-rate", group, name)],
                            entities=ref,
                        )

    # Yes or no, from more than one fact

    def eligibility(self) -> Iterator[Question]:
        def yes_no(key: str, text: str, answer: bool, needs: list[Need], *refs: str) -> Question:
            return Question(
                key, "eligibility", text, answer, "yes" if answer else "no", needs, entities=refs
            )

        plans = {p.id: p for p in self.kinds["broadband-plan"]}
        for town in self.kinds["coverage-area"]:
            available = {p.id for p in self.site.available_in(town)}
            for plan in self.on_sale("broadband-plan"):
                needs = [
                    self.need("coverage-area", town, "fastest_broadband_plan"),
                    self.need("coverage-area", town, "full_fibre_available"),
                    self.need("broadband-plan", plan, "download_mbps"),
                    self.need("broadband-plan", plan, "technology"),
                ]
                fastest = plans[self.value("coverage-area", town, "fastest_broadband_plan")]
                if fastest.id != plan.id:
                    needs.append(self.need("broadband-plan", fastest, "download_mbps"))
                for wording in ("Can I get {p} in {t}?", "Is {p} available in {t}?"):
                    yield yes_no(
                        f"available:{plan.id}:{town.id}",
                        wording.format(p=plan.name, t=town.name),
                        plan.id in available,
                        needs,
                        f"coverage-area.{town.id}",
                        f"broadband-plan.{plan.id}",
                        f"broadband-plan.{fastest.id}",
                    )
        for zone in self.kinds["roaming-zone"]:
            for country, plan in itertools.product(zone.countries, self.on_sale("plan")):  # type: ignore[attr-defined]
                included = zone.id in self.value("plan", plan, "included_roaming_zones")
                for wording in (
                    "Is roaming in {c} included in {p}?",
                    "On {p}, can I use my phone in {c} without paying the daily rate?",
                ):
                    yield yes_no(
                        f"roaming-included:{plan.id}:{country}",
                        wording.format(c=country, p=plan.name),
                        included,
                        [
                            self.need("roaming-zone", zone, "countries", country),
                            self.need("plan", plan, "included_roaming_zones", zone.id),
                        ],
                        f"roaming-zone.{zone.id}",
                        f"plan.{plan.id}",
                    )
        groups = (
            ("add-on", "eligible_plans", "plan", "Can I add {i} to {p}?"),
            ("extra", "available_with", "broadband-plan", "Can I get {i} with {p}?"),
            ("promotion", "applies_to", None, "Does the {i} apply to {p}?"),
        )
        every_plan = {p.id: ("plan", p) for p in self.kinds["plan"]}
        every_plan |= {p.id: ("broadband-plan", p) for p in self.kinds["broadband-plan"]}
        for kind, name, plan_kind, wording in groups:
            for item in self.kinds[kind]:
                listed = self.value(kind, item, name)
                same_kind = {every_plan[plan_id][0] for plan_id in listed}
                candidates = [
                    (k, p)
                    for k, p in every_plan.values()
                    if k in ({plan_kind} if plan_kind else same_kind)
                    and self.value(k, p, "open_to_new_customers")
                ]
                for candidate_kind, plan in candidates:
                    yield yes_no(
                        f"goes-with:{item.id}:{plan.id}",
                        wording.format(i=item.name, p=plan.name),
                        plan.id in listed,
                        # A no can only be shown by the whole list, a yes by the one entry.
                        [self.need(kind, item, name, plan.id if plan.id in listed else None)],
                        f"{kind}.{item.id}",
                        f"{candidate_kind}.{plan.id}",
                    )
        for device, plan in itertools.product(self.kinds["device"], self.on_sale("plan")):
            both = (
                self.value("device", device, "network") == "5G"
                and self.value("plan", plan, "network") == "5G"
            )
            yield yes_no(
                f"gets-5g:{device.id}:{plan.id}",
                f"Will I get 5G with the {device.name} on {plan.name}?",
                both,
                [self.need("device", device, "network"), self.need("plan", plan, "network")],
                f"device.{device.id}",
                f"plan.{plan.id}",
            )

    # Arithmetic over more than one fact

    def computations(self) -> Iterator[Question]:
        def total(key: str, text: str, pence: int, needs: list[Need], *refs: str) -> Question:
            return Question(
                key, "compute", text, pence, money(pence, plain=True), needs, entities=refs
            )

        for device in self.kinds["device"]:
            upfront = self.value("device", device, "upfront_price_pence")
            monthly = self.value("device", device, "monthly_instalment_pence")
            months = self.value("device", device, "instalment_months")
            needs = [
                self.need("device", device, "upfront_price_pence"),
                self.need("device", device, "monthly_instalment_pence"),
                self.need("device", device, "instalment_months"),
            ]
            for wording in (
                "What's the total I pay for the {n}, upfront plus all the monthly payments?",
                "Adding the upfront cost and every instalment, what does the {n} cost in all?",
            ):
                yield total(
                    f"device-total:{device.id}",
                    wording.format(n=device.name),
                    upfront + monthly * months,
                    needs,
                    f"device.{device.id}",
                )
            for plan in self.on_sale("plan"):
                price = self.value("plan", plan, "monthly_price_pence")
                for wording in (
                    "How much a month in total for the {d} on {p}?",
                    "What's the combined monthly cost of the {d} and {p}?",
                ):
                    yield total(
                        f"bundle:{device.id}:{plan.id}",
                        wording.format(d=device.name, p=plan.name),
                        monthly + price,
                        [
                            self.need("device", device, "monthly_instalment_pence"),
                            self.need("plan", plan, "monthly_price_pence"),
                        ],
                        f"device.{device.id}",
                        f"plan.{plan.id}",
                    )
        for plan in self.on_sale("broadband-plan"):
            price = self.value("broadband-plan", plan, "monthly_price_pence")
            setup = self.value("broadband-plan", plan, "setup_fee_pence")
            term = self.value("broadband-plan", plan, "contract_months")
            needs = [
                self.need("broadband-plan", plan, "monthly_price_pence"),
                self.need("broadband-plan", plan, "setup_fee_pence"),
            ]
            yield total(
                f"first-year:{plan.id}",
                f"What does {plan.name} cost over the first 12 months, including any setup fee?",
                price * 12 + setup,
                needs,
                f"broadband-plan.{plan.id}",
            )
            yield total(
                f"whole-contract:{plan.id}",
                f"What's the total cost of {plan.name} over its minimum term, setup fee included?",
                price * term + setup,
                [*needs, self.need("broadband-plan", plan, "contract_months")],
                f"broadband-plan.{plan.id}",
            )
        for zone in self.kinds["roaming-zone"]:
            rate = self.value("roaming-zone", zone, "daily_rate_pence")
            trips = itertools.product(zone.countries, self.on_sale("plan"), (3, 5, 7, 10, 14))  # type: ignore[attr-defined]
            for country, plan, days in trips:
                included = zone.id in self.value("plan", plan, "included_roaming_zones")
                yield total(
                    f"trip:{country}:{plan.id}:{days}",
                    f"I'm on {plan.name} and going to {country} for {days} days. "
                    "What will roaming cost me if I use my phone every day?",
                    0 if included else rate * days,
                    [
                        self.need("roaming-zone", zone, "countries", country),
                        self.need("roaming-zone", zone, "daily_rate_pence"),
                        self.need("plan", plan, "included_roaming_zones", zone.id),
                    ],
                    f"roaming-zone.{zone.id}",
                    f"plan.{plan.id}",
                )
        for group in self.kinds["call-rate"]:
            rate = self.value("call-rate", group, "pence_per_minute")
            calls = itertools.product(group.countries, self.on_sale("plan"), (10, 20, 45))  # type: ignore[attr-defined]
            for country, plan, minutes in calls:
                included = plan.id in self.value("call-rate", group, "included_in_plans")
                yield total(
                    f"call:{country}:{plan.id}:{minutes}",
                    f"I'm on {plan.name}. What does a {minutes}-minute call from the UK to "
                    f"{country} cost?",
                    0 if included else rate * minutes,
                    [
                        self.need("call-rate", group, "countries", country),
                        self.need("call-rate", group, "pence_per_minute"),
                        self.need(
                            "call-rate", group, "included_in_plans", plan.id if included else None
                        ),
                    ],
                    f"call-rate.{group.id}",
                    f"plan.{plan.id}",
                )
        every_plan = {p.id: ("plan", p) for p in self.kinds["plan"]}
        every_plan |= {p.id: ("broadband-plan", p) for p in self.kinds["broadband-plan"]}
        for promotion in self.kinds["promotion"]:
            discount = self.value("promotion", promotion, "monthly_discount_pence")
            months = self.value("promotion", promotion, "discount_months")
            for plan_id in self.value("promotion", promotion, "applies_to"):
                kind, plan = every_plan[plan_id]
                price = self.value(kind, plan, "monthly_price_pence")
                refs = (f"promotion.{promotion.id}", f"{kind}.{plan.id}")
                member = self.need("promotion", promotion, "applies_to", plan.id)
                yield total(
                    f"offer-price:{promotion.id}:{plan.id}",
                    f"What do I pay a month for {plan.name} while the {promotion.name} discount "
                    "is running?",
                    price - discount,
                    [
                        member,
                        self.need("promotion", promotion, "monthly_discount_pence"),
                        self.need(kind, plan, "monthly_price_pence"),
                    ],
                    *refs,
                )
                yield total(
                    f"offer-saving:{promotion.id}:{plan.id}",
                    f"How much does the {promotion.name} save me in total on {plan.name}?",
                    discount * months,
                    [
                        member,
                        self.need("promotion", promotion, "monthly_discount_pence"),
                        self.need("promotion", promotion, "discount_months"),
                    ],
                    *refs,
                )

    # Which of two

    def comparisons(self) -> Iterator[Question]:
        fields = {
            "plan": (
                ("monthly_price_pence", "Which is cheaper a month, {a} or {b}?", min),
                ("data_gb", "Which gives more data, {a} or {b}?", max),
                ("contract_months", "Which has the shorter contract, {a} or {b}?", min),
            ),
            "broadband-plan": (
                ("monthly_price_pence", "Which costs less a month, {a} or {b}?", min),
                ("download_mbps", "Which is faster, {a} or {b}?", max),
                ("upload_mbps", "Which has the faster upload speed, {a} or {b}?", max),
                ("setup_fee_pence", "Which has the lower setup fee, {a} or {b}?", min),
            ),
            "device": (
                ("upfront_price_pence", "Which is cheaper upfront, the {a} or the {b}?", min),
                (
                    "monthly_instalment_pence",
                    "Which has the lower monthly payments, the {a} or the {b}?",
                    min,
                ),
                ("storage_gb", "Which has more storage, the {a} or the {b}?", max),
                ("warranty_months", "Which has the longer warranty, the {a} or the {b}?", max),
            ),
            "coverage-area": (
                ("mobile_5g_percent", "Where is your 5G coverage better, {a} or {b}?", max),
                ("mobile_4g_percent", "Which has better 4G coverage, {a} or {b}?", max),
            ),
        }
        for kind, specs in fields.items():
            entities = self.on_sale(kind) if "plan" in kind else self.kinds[kind]
            for (a, b), (name, wording, best) in itertools.product(
                itertools.combinations(entities, 2), specs
            ):
                x, y = self.value(kind, a, name), self.value(kind, b, name)
                if "unlimited" in (x, y):
                    x, y = (float("inf") if v == "unlimited" else v for v in (x, y))
                if x == y:
                    answer, text = "same", "they are the same"
                else:
                    winner = a if best(x, y) == x else b
                    answer, text = winner.id, winner.name
                yield Question(
                    f"compare:{name}:{a.id}:{b.id}",
                    "compare",
                    wording.format(a=a.name, b=b.name),
                    answer,
                    text,
                    [self.need(kind, a, name), self.need(kind, b, name)],
                    entities=(f"{kind}.{a.id}", f"{kind}.{b.id}"),
                )

    # Troubleshooting steps

    def procedures(self) -> Iterator[Question]:
        for procedure in self.kinds["procedure"]:
            steps = procedure.steps  # type: ignore[attr-defined]
            symptom = procedure.symptom  # type: ignore[attr-defined]
            order = [self.need("procedure", procedure, "step_order")]
            ref = (f"procedure.{procedure.id}",)
            all_steps = self.site.show("step_order", [s.id for s in steps], procedure)
            for wording in (
                "{s} What are the steps to sort it out, in order?",
                "What's the full troubleshooting procedure for this: {n}?",
            ):
                yield Question(
                    f"steps:{procedure.id}",
                    "procedure",
                    wording.format(s=symptom, n=small(procedure.name)),
                    [s.id for s in steps],
                    all_steps,
                    order,
                    entities=ref,
                )
            for wording in (
                "{s} What's the first thing to try?",
                "For this problem, what is step one: {n}?",
            ):
                yield Question(
                    f"first-step:{procedure.id}",
                    "procedure",
                    wording.format(s=symptom, n=small(procedure.name)),
                    steps[0].id,
                    steps[0].instruction,
                    order,
                    entities=ref,
                )
            for before, after in itertools.pairwise(steps):
                yield Question(
                    f"next-step:{procedure.id}:{before.id}",
                    "procedure",
                    f'{procedure.name}. I have done this step: "{before.instruction}" '
                    "What comes next?",
                    after.id,
                    after.instruction,
                    order,
                    entities=ref,
                )
            for step in steps:
                who = self.value("procedure", procedure, f"{step.id}.actioned_by")
                yield Question(
                    f"who-does:{procedure.id}:{step.id}",
                    "procedure",
                    f'{procedure.name}. Who does this step, me or the agent: "{step.instruction}"',
                    who,
                    self.site.show("actioned_by", who),
                    [self.need("procedure", procedure, f"{step.id}.actioned_by")],
                    entities=ref,
                )

    # What used to be true

    def history(self) -> Iterator[Question]:
        for _, kind, entity in self.site.entities:
            for change in entity.changes:
                atom = f"{kind}.{entity.id}.{change.field}"
                when = long_date(change.changed_on)
                was = Need(atom, change.previous_value)
                ref = (f"{kind}.{entity.id}",)
                if isinstance(change.previous_value, bool):
                    before = (
                        f"Before {when}, could a new customer order {entity.name}?",
                        f"Was {entity.name} on sale to new customers before {when}?",
                    )
                else:
                    before = (
                        f"What was the {label(change.field)} of {entity.name} before {when}?",
                        f"What did the {label(change.field)} of {entity.name} change from on {when}?",
                    )
                for text in before:
                    yield Question(
                        f"before:{atom}:{change.changed_on}",
                        "history",
                        text,
                        change.previous_value,
                        self.site.show(change.field, change.previous_value, entity),
                        [was],
                        entities=ref,
                    )
                latest = max(c.changed_on for c in entity.changes if c.field == change.field)
                if change.changed_on == latest:
                    if change.field == "open_to_new_customers":
                        dated: tuple[str, ...] = (
                            f"On what date did {entity.name} last open or close to new customers?",
                            f"When did {entity.name} last open or close to new customers?",
                        )
                    else:
                        dated = (
                            f"When did the {label(change.field)} of {entity.name} last change?",
                            f"On what date did {entity.name} last change its {label(change.field)}?",
                        )
                    for text in dated:
                        yield Question(
                            f"changed-on:{atom}",
                            "history",
                            text,
                            change.changed_on.isoformat(),
                            when,
                            [Need(atom, change.previous_value, announced=True)],
                            entities=ref,
                        )

    # Things a team of people does

    def hand_offs(self) -> Iterator[Question]:
        for policy in self.kinds["policy"]:
            for name, team in policy.parameters.items():  # type: ignore[attr-defined]
                if name not in TEAM_PARAMETERS:
                    continue
                for request in HAND_OFF[policy.id]:
                    yield Question(
                        f"hand-off:{policy.id}",
                        "hand_off",
                        request,
                        team,
                        f"the {team}",
                        [self.need("policy", policy, name)],
                        expected="hand_off",
                        entities=(f"policy.{policy.id}",),
                    )

    def answerable(self) -> list[Question]:
        return [
            *self.lookups(),
            *self.countries(),
            *self.eligibility(),
            *self.computations(),
            *self.comparisons(),
            *self.procedures(),
            *self.history(),
            *self.hand_offs(),
        ]

    # Things the facts cannot answer

    def to_decline(self) -> list[Question]:
        found = []
        for what, (names, wordings) in UNKNOWN.items():
            for name, wording in itertools.product(names, wordings):
                found.append(
                    Question(
                        f"unknown-{what.replace(' ', '-')}:{name}",
                        "unknown_product",
                        wording.format(n=name),
                        None,
                        f"There is no {what} called {name} in the facts.",
                        expected="decline",
                    )
                )
        for kind, wordings in UNKNOWN_DETAILS.items():
            for entity, wording in itertools.product(self.kinds[kind], wordings):
                found.append(
                    Question(
                        f"unknown-detail:{kind}.{entity.id}",
                        "unknown_detail",
                        wording.format(n=entity.name),
                        None,
                        f"The facts do not hold this detail of {entity.name}.",
                        expected="decline",
                        entities=(f"{kind}.{entity.id}",),
                    )
                )
        for text in OUT_OF_SCOPE:
            found.append(
                Question(
                    f"out-of-scope:{text}",
                    "out_of_scope",
                    text,
                    None,
                    "This is outside what the support agent covers.",
                    expected="decline",
                )
            )
        return found


def bucket(seed: int, name: str) -> int:
    return int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest(), 16) % 100


def styled(text: str, style: str, rng: random.Random) -> str:
    if style == "casual":
        greeting = rng.choice(GREETINGS)
        first = text.split(" ", 1)[0]
        if greeting.endswith(", ") and first in OPENING_WORDS:
            text = text[0].lower() + text[1:]
        return greeting + text + rng.choice(("", "", " Thanks.", " Cheers."))
    if style == "context":
        return rng.choice(CONTEXTS) + text
    if style == "terse":
        return text.lower().rstrip("?.")
    return text


def family(question: Question) -> str:
    """The type and, within it, the kind of question: `eligibility/available`."""
    return f"{question.type}/{question.key.split(':')[0]}"


def balanced(pool: list[Question], rng: random.Random) -> list[Question]:
    """Drop yes/no questions until each type in `BALANCED` has as many of one as the other."""
    kept = [q for q in pool if q.type not in BALANCED]
    by_answer: dict[tuple[str, Any], list[str]] = {}
    for question in pool:
        if question.type in BALANCED:
            keys = by_answer.setdefault((question.type, question.answer), [])
            if question.key not in keys:
                keys.append(question.key)
    allowed: set[str] = set()
    for kind in BALANCED:
        answers = [keys for (name, _), keys in sorted(by_answer.items()) if name == kind]
        room = min(len(keys) for keys in answers) if len(answers) > 1 else 0
        for keys in answers:
            allowed |= set(rng.sample(sorted(keys), room))
    return kept + [q for q in pool if q.type in BALANCED and q.key in allowed]


def choose(
    pool: list[Question],
    total: int,
    shares: dict[str, float],
    rng: random.Random,
    by_family: bool = False,
) -> list:
    """Pick `total` questions, as (question, style), spread over types and over facts.

    `shares` is by type, or by family when `by_family` is set.
    """

    def group(question: Question) -> str:
        return family(question) if by_family else question.type

    by_type: dict[str, list[Question]] = {}
    for question in sorted(pool, key=lambda q: (q.type, q.key, q.text)):
        by_type.setdefault(group(question), []).append(question)
    queues: dict[str, list[Question]] = {}
    for kind, questions in by_type.items():
        rng.shuffle(questions)
        seen: dict[str, int] = {}
        ranked = []
        for question in questions:
            seen[question.key] = seen.get(question.key, 0) + 1
            ranked.append((seen[question.key], question))
        # Every fact is asked about once before any fact is asked about twice.
        ranked.sort(key=lambda pair: pair[0])
        queues[kind] = [question for _, question in ranked]

    chosen: list[Question] = []
    for kind, queue in queues.items():
        take = min(len(queue), round(total * shares.get(kind, 0)))
        chosen += queue[:take]
        queues[kind] = queue[take:]
    open_types = [kind for kind in sorted(queues) if kind.split("/")[0] not in CAPPED]
    while len(chosen) < total and any(queues[kind] for kind in open_types):
        for kind in open_types:
            if queues[kind] and len(chosen) < total:
                chosen.append(queues[kind].pop(0))

    names, weights = list(STYLES), list(STYLES.values())
    picked = [(question, rng.choices(names, weights)[0]) for question in chosen]
    # When distinct questions run out, earlier ones are asked again in another style.
    used = {id(question): {style} for question, style in picked}
    passes = 1
    while len(picked) < total:
        passes += 1
        if passes > MAX_WORDINGS_OF_ONE_QUESTION:
            raise ValueError(
                f"Only {len(picked)} questions can be made, and {total} were asked for"
            )
        again = [question for question in chosen if question.type not in CAPPED]
        rng.shuffle(again)
        for question in again:
            if len(picked) == total:
                break
            style = rng.choice([s for s in names if s not in used[id(question)]])
            used[id(question)].add(style)
            picked.append((question, style))
    return picked[:total]


def relevant_documents(needs: list[dict], records: list[dict]) -> dict[str, set[int]]:
    """Which documents state which of a question's needs. Records are the kb manifest."""
    found: dict[str, set[int]] = {}
    for record in records:
        for index, need in enumerate(needs):
            mentioned = any(
                m["atom"] == need["atom"] and m["value"] == need["value"]
                for m in record.get("mentions_earlier", [])
            )
            stated = not need["announced"] and any(
                s["atom"] == need["atom"]
                and s["value"] == need["value"]
                and (s["part"] is None or need["item"] in s["part"])
                for s in record["states"]
            )
            if mentioned or stated:
                found.setdefault(record["doc_id"], set()).add(index)
    return found


class DocumentIndex:
    """The same answer as `relevant_documents`, for many questions against one manifest."""

    def __init__(self, records: list[dict]) -> None:
        self.stated: dict[tuple[str, str], list[tuple[str, list[str] | None]]] = {}
        self.mentioned: dict[tuple[str, str], list[str]] = {}
        for record in records:
            for s in record["states"]:
                key = (s["atom"], json.dumps(s["value"]))
                self.stated.setdefault(key, []).append((record["doc_id"], s["part"]))
            for m in record.get("mentions_earlier", []):
                key = (m["atom"], json.dumps(m["value"]))
                self.mentioned.setdefault(key, []).append(record["doc_id"])

    def relevant(self, needs: list[dict]) -> dict[str, set[int]]:
        found: dict[str, set[int]] = {}
        for index, need in enumerate(needs):
            key = (need["atom"], json.dumps(need["value"]))
            for doc_id in self.mentioned.get(key, []):
                found.setdefault(doc_id, set()).add(index)
            if need["announced"]:
                continue
            for doc_id, part in self.stated.get(key, []):
                if part is None or need["item"] in part:
                    found.setdefault(doc_id, set()).add(index)
        return found


def build(facts_dir: Path, out_dir: Path, seed: int = DEFAULT_SEED) -> dict:
    """Write retrieval.jsonl, generation.jsonl and manifest.json, and return the manifest."""
    areas = load_all(facts_dir)
    bank = Bank(areas)
    earlier: dict[str, list[Any]] = {}
    for _, kind, entity in bank.site.entities:
        for change in entity.changes:
            earlier.setdefault(f"{kind}.{entity.id}.{change.field}", []).append(
                change.previous_value
            )
    held_out = {
        f"{kind}.{entity.id}"
        for _, kind, entity in bank.site.entities
        if bucket(seed, f"{kind}.{entity.id}") < HELD_OUT_PERCENT
    }

    def split_of(question: Question) -> str:
        if question.entities:
            return "held_out" if held_out & set(question.entities) else "development"
        return "held_out" if bucket(seed, question.key) < HELD_OUT_PERCENT else "development"

    def record(question: Question, style: str, split: str, rng: random.Random) -> dict:
        text = styled(question.text, style, rng)
        return {
            "id": "q-" + hashlib.sha256(text.encode()).hexdigest()[:12],
            "text": text,
            # The wording before any style was applied.
            "plain": question.text,
            "type": question.type,
            "style": style,
            "split": split,
            "expected": question.expected,
            "answer": question.answer,
            "answer_text": question.answer_text,
            "needs": [
                {"atom": n.atom, "value": n.value, "item": n.item, "announced": n.announced}
                for n in question.needs
            ],
            "traps": [
                {"atom": n.atom, "value": value}
                for n in question.needs
                for value in earlier.get(n.atom, [])
                if value != n.value
            ],
            "entities": list(question.entities),
            "key": question.key,
        }

    def unique(rows: list[dict]) -> list[dict]:
        seen: set[str] = set()
        kept = []
        for row in rows:
            if row["id"] not in seen:
                seen.add(row["id"])
                kept.append(row)
        return kept

    answerable, to_decline = bank.answerable(), bank.to_decline()
    retrieval: list[dict] = []
    generation: list[dict] = []
    mix: dict[str, float] = {}
    for split in ("development", "held_out"):
        rng = random.Random(f"{seed}:{split}")
        pool = balanced([q for q in answerable if split_of(q) == split], rng)
        size = SIZES["retrieval"][split]
        # A question that names several products is held out when any one of them is, so
        # the held-out pool leans towards those questions. The held-out set is therefore
        # drawn to the same mix of families as the development set came out with.
        picked = choose(pool, size + 200, mix or SHARES, rng, by_family=bool(mix))
        if not mix:
            for question, _ in picked:
                mix[family(question)] = mix.get(family(question), 0) + 1 / len(picked)
        # A few extra are drawn so that two wordings that came out the same can be dropped.
        rows = unique([record(q, s, split, rng) for q, s in picked])
        if len(rows) < size:
            raise ValueError(f"Only {len(rows)} distinct {split} retrieval questions")
        rows = rows[:size]
        retrieval += rows

        size = SIZES["generation"][split]
        declined = round(size * DECLINE_SHARE)
        decline_pool = [q for q in to_decline if split_of(q) == split]
        shares = {"unknown_product": 0.45, "unknown_detail": 0.45, "out_of_scope": 0.10}
        extra = unique(
            [record(q, s, split, rng) for q, s in choose(decline_pool, declined + 20, shares, rng)]
        )[:declined]
        sample = rng.sample(rows, size - len(extra)) + extra
        rng.shuffle(sample)
        for position, row in enumerate(sample):
            subsets = []
            if split == "development":
                subsets += ["smoke"] if position < SMOKE else []
                subsets += ["nightly"] if position < NIGHTLY else []
            subsets += ["gold"] if position < GOLD[split] else []
            subsets += ["gold_blind"] if position < BLIND[split] else []
            generation.append(row | {"subsets": subsets})

    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for name, rows in (("retrieval", retrieval), ("generation", generation)):
        with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                line = json.dumps(row, ensure_ascii=False)
                digest.update(line.encode())
                handle.write(line + "\n")

    def count(rows: list[dict], key: str) -> dict[str, int]:
        values = sorted({row[key] for row in rows})
        return {value: sum(1 for row in rows if row[key] == value) for value in values}

    asked = {need["atom"] for row in retrieval for need in row["needs"]}
    manifest: dict[str, Any] = {
        "seed": seed,
        "facts_as_of": bank.today.isoformat(),
        "facts_sha256": facts_hash(facts_dir),
        "content_sha256": digest.hexdigest(),
        "held_out_products_and_policies": len(held_out),
        "products_and_policies": len(bank.site.entities),
        "distinct_questions_available": {
            "answerable": len({q.key for q in answerable}),
            "answerable_wordings": len(answerable),
            "to_decline_wordings": len(to_decline),
        },
        "facts": len(bank.truth),
        "facts_asked_about_in_retrieval": len(asked),
    }
    for name, rows in (("retrieval", retrieval), ("generation", generation)):
        manifest[name] = {
            "questions": len(rows),
            "distinct_question_keys": len({row["key"] for row in rows}),
            "by_split": count(rows, "split"),
            "by_type": count(rows, "type"),
            "by_style": count(rows, "style"),
            "by_expected": count(rows, "expected"),
            "with_a_trap": sum(1 for row in rows if row["traps"]),
        }
    manifest["generation"]["subsets"] = {
        name: sum(1 for row in generation if name in row["subsets"])
        for name in ("smoke", "nightly", "gold", "gold_blind")
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--out", type=data_path, default="data/questions")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    print(json.dumps(build(args.facts, args.out, args.seed), indent=2))


if __name__ == "__main__":
    main()
