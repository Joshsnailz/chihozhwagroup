"""Build the knowledge base: the documents a support agent searches.

Every document is written from the facts, and records which facts it states and with
what value. That record is the answer key for retrieval: a document is relevant to a
question when it states the fact the question rests on, with the value that is true
today.

The knowledge base is messy on purpose, in the ways a real one is:

- The same fact is stated in many places: a help article, an agent note, a one-line
  FAQ, a town page, a comparison page, a price guide.
- Formats differ: HTML, Markdown, plain text, and price tables in PDF.
- Out-of-date pages are left in. The site is rebuilt as it stood the day before each
  recorded change, and any page that said something different then is kept as a stale
  copy. Some stale copies carry a date and some do not.

Nothing here is random except small presentation choices, which are drawn from the seed
and the document's id, so the same command gives the same files.
"""

import argparse
import datetime as dt
import hashlib
import html
import itertools
import json
import random
import shutil
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from chihozhwagroup.config import data_path
from chihozhwagroup.facts import DESCRIPTIVE_FIELDS, Entity, Facts, load_all
from chihozhwagroup.mockdata import facts_hash, value_on

DEFAULT_SEED = 20261201
COMPANY = "Chihozhwa Group"
EXTENSIONS = {"html": "html", "markdown": "md", "text": "txt", "pdf": "pdf"}
SHARE_OF_STALE_PAGES_WITH_A_DATE = 0.6

LABELS = {
    "data_gb": "data allowance",
    "download_mbps": "download speed",
    "upload_mbps": "upload speed",
    "guaranteed_download_mbps": "guaranteed download speed",
    "storage_gb": "storage",
    "mobile_4g_percent": "4G coverage",
    "mobile_5g_percent": "5G coverage",
    "opens_hour": "opens at",
    "closes_hour": "closes at",
    "actioned_by": "carried out by",
    "included_roaming_zones": "roaming zones included",
    "esim_supported": "eSIM supported",
    "pence_per_minute": "price per minute",
    "pence_per_text": "price per text",
}
UNITS = {
    "_working_days": "working day",
    "_days": "day",
    "_months": "month",
    "_hours": "hour",
    "_minutes": "minute",
}
ACTORS = {
    "agent": "a support agent",
    "customer": "the customer",
    "automatic": "the system, automatically",
}


def money(pence: int, plain: bool = False) -> str:
    if pence == 0 and not plain:
        return "free"
    if pence < 100 and not plain:
        return f"{pence}p"
    pounds = f"{pence / 100:.2f}"
    return "£" + (pounds.removesuffix(".00") if not plain else pounds)


def long_date(day: dt.date) -> str:
    return f"{day.day} {day:%B %Y}"


def label(field_name: str) -> str:
    name = field_name.rsplit(".", 1)[-1]
    if name in LABELS:
        return LABELS[name]
    for suffix in ("_pence", "_percent", "_gb", "_mbps", "_hour", *UNITS):
        # `free_moves_per_12_months` is a count in a period: the period stays in the label.
        if name.endswith(suffix) and not (suffix in UNITS and "_per_" in name):
            name = name.removesuffix(suffix)
            break
    # `amount_pence_per_day` is shown as money, so its label is "amount per day".
    return name.replace("pence_per_", "per_").replace("_", " ")


@dataclass
class Doc:
    slug: str
    family: str
    format: str
    title: str
    audience: str = "customer"
    blocks: list[tuple] = field(default_factory=list)
    # atom id -> (value stated, and for a list value the items covered when not all are)
    stated: dict[str, tuple[Any, list[str] | None]] = field(default_factory=dict)
    # Earlier values the document mentions while saying they no longer hold.
    mentions: list[tuple[str, Any]] = field(default_factory=list)

    def h(self, text: str) -> None:
        self.blocks.append(("h", text))

    def p(self, text: str) -> None:
        self.blocks.append(("p", text))

    def pairs(self, rows: list[tuple[str, str]]) -> None:
        self.blocks.append(("pairs", rows))

    def steps(self, items: list[str]) -> None:
        self.blocks.append(("steps", items))

    def table(self, header: list[str], rows: list[list[str]]) -> None:
        self.blocks.append(("table", header, rows))

    def fingerprint(self) -> str:
        return json.dumps(sorted(self.stated.items()), default=str)


def as_markdown(doc: Doc, note: str | None) -> str:
    out = [f"# {doc.title}", ""]
    if note:
        out += [f"_{note}_", ""]
    for block in doc.blocks:
        match block:
            case ("h", text):
                out += [f"## {text}", ""]
            case ("p", text):
                out += [text, ""]
            case ("pairs", rows):
                out += [f"- **{name.capitalize()}:** {value}" for name, value in rows] + [""]
            case ("steps", items):
                out += [f"{i}. {item}" for i, item in enumerate(items, 1)] + [""]
            case ("table", header, rows):
                out += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                out += ["| " + " | ".join(row) + " |" for row in rows] + [""]
    return "\n".join(out)


def as_text(doc: Doc, note: str | None) -> str:
    out = [doc.title.upper(), ""]
    if note:
        out += [note, ""]
    for block in doc.blocks:
        match block:
            case ("h", text):
                out += [text.upper(), ""]
            case ("p", text):
                out += [text, ""]
            case ("pairs", rows):
                out += [f"{name.capitalize()}: {value}" for name, value in rows] + [""]
            case ("steps", items):
                out += [f"{i}. {item}" for i, item in enumerate(items, 1)] + [""]
            case ("table", header, rows):
                out += [
                    "; ".join(f"{h}: {c}" for h, c in zip(header, row, strict=True)) for row in rows
                ]
                out += [""]
    return "\n".join(out)


def as_html(doc: Doc, note: str | None) -> str:
    e = html.escape
    section = doc.family.replace("-", " ").capitalize()
    out = [
        "<!doctype html>",
        '<html lang="en-GB">',
        f'<head><meta charset="utf-8"><title>{e(doc.title)} | {COMPANY} Help</title></head>',
        "<body>",
        f'<nav><a href="/help">Help</a> &rsaquo; <a href="/help/{e(doc.family)}">{e(section)}</a></nav>',
        f"<main><h1>{e(doc.title)}</h1>",
    ]
    if note:
        out.append(f'<p class="updated">{e(note)}</p>')
    for block in doc.blocks:
        match block:
            case ("h", text):
                out.append(f"<h2>{e(text)}</h2>")
            case ("p", text):
                out.append(f"<p>{e(text)}</p>")
            case ("pairs", rows):
                out.append("<dl>")
                out += [f"<dt>{e(n.capitalize())}</dt><dd>{e(v)}</dd>" for n, v in rows]
                out.append("</dl>")
            case ("steps", items):
                out += ["<ol>", *(f"<li>{e(item)}</li>" for item in items), "</ol>"]
            case ("table", header, rows):
                out.append("<table><thead><tr>")
                out += [f"<th>{e(h)}</th>" for h in header]
                out.append("</tr></thead><tbody>")
                out += [
                    "<tr>" + "".join(f"<td>{e(cell)}</td>" for cell in row) + "</tr>"
                    for row in rows
                ]
                out.append("</tbody></table>")
    out += [
        "</main>",
        f'<footer>{COMPANY}. Prices include VAT. <a href="/help/contact">Contact us</a></footer>',
        "</body></html>",
    ]
    return "\n".join(out) + "\n"


def write_pdf(doc: Doc, note: str | None, path: Path) -> None:
    styles = getSampleStyleSheet()
    parts: list = [Paragraph(html.escape(doc.title), styles["Title"])]
    if note:
        parts.append(Paragraph(html.escape(note), styles["Italic"]))
    for block in doc.blocks:
        match block:
            case ("h", text):
                parts.append(Paragraph(html.escape(text), styles["Heading2"]))
            case ("p", text):
                parts.append(Paragraph(html.escape(text), styles["BodyText"]))
            case ("pairs", rows):
                parts += [
                    Paragraph(html.escape(f"{n.capitalize()}: {v}"), styles["BodyText"])
                    for n, v in rows
                ]
            case ("steps", items):
                parts += [
                    Paragraph(html.escape(f"{i}. {item}"), styles["BodyText"])
                    for i, item in enumerate(items, 1)
                ]
            case ("table", header, rows):
                table = Table([header, *rows], repeatRows=1)
                table.setStyle(
                    TableStyle(
                        [
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                            ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ]
                    )
                )
                parts.append(table)
        parts.append(Spacer(1, 8))
    # invariant: no creation time or random id in the file, so the bytes are repeatable.
    SimpleDocTemplate(str(path), pagesize=A4, title=doc.title, author=COMPANY, invariant=1).build(
        parts
    )


class Site:
    """The whole knowledge base as it stood on one day."""

    def __init__(self, areas: list[Facts], day: dt.date) -> None:
        self.areas = areas
        self.day = day
        self.entities = [(facts.area, kind, e) for facts in areas for kind, e in facts.entities()]
        self.names = {e.id: e.name for _, _, e in self.entities}
        self.by_kind: dict[str, list[Entity]] = {}
        for _, kind, entity in self.entities:
            self.by_kind.setdefault(kind, []).append(entity)

    # Reading and showing values

    def fields(self, entity: Entity) -> list[str]:
        plain = entity.model_dump(mode="json", exclude=set(DESCRIPTIVE_FIELDS))
        names = [name for name, value in plain.items() if value is not None]
        return names + list(entity.nested_values())

    def value(self, entity: Entity, name: str) -> Any:
        nested = entity.nested_values()
        value = nested[name] if name in nested else value_on(entity, name, self.day)
        return value.isoformat() if isinstance(value, dt.date) else value

    def show(self, name: str, value: Any, entity: Entity | None = None) -> str:
        last = name.rsplit(".", 1)[-1]
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, list):
            if last == "step_order":
                steps = {step.id: step.instruction for step in entity.steps}  # type: ignore[union-attr]
                return "; then ".join(steps[step].rstrip(".") for step in value)
            return ", ".join(str(self.names.get(item, item)) for item in value) or "none"
        if last == "actioned_by":
            return ACTORS[value]
        if isinstance(value, int):
            # A price is named `..._pence`, or `pence_per_...` when it is a rate.
            if last.endswith("_pence") or "pence_per_" in last:
                return money(value)
            if last.endswith("_percent"):
                return f"{value}%"
            if last.endswith("_gb"):
                return f"{value} GB"
            if last.endswith("_mbps"):
                return f"{value} Mbps"
            if last.endswith("_hour"):
                return "midnight" if value in (0, 24) else f"{value}:00"
            for suffix, unit in UNITS.items():
                # `free_moves_per_12_months` is a count in a period, not a length of time.
                if last.endswith(suffix) and "_per_" not in last:
                    return f"{value} {unit}{'' if value == 1 else 's'}"
            return str(value)
        if last in ("starts_on", "ends_on"):
            return long_date(dt.date.fromisoformat(value))
        if last == "data_gb":
            return value
        if last == "tool":
            return value
        return self.names.get(value, value).replace("_", " ")

    def say(
        self, doc: Doc, kind: str, entity: Entity, name: str, part: list[str] | None = None
    ) -> str:
        """Show one fact in a document, and record that the document states it."""
        value = self.value(entity, name)
        doc.stated[f"{kind}.{entity.id}.{name}"] = (value, part)
        return self.show(name, value, entity)

    def all_pairs(
        self, doc: Doc, kind: str, entity: Entity, skip: tuple[str, ...] = ()
    ) -> list[tuple[str, str]]:
        rows = []
        for name in self.fields(entity):
            if name.endswith(skip) or name == "step_order" or "." in name:
                continue
            rows.append((label(name), self.say(doc, kind, entity, name)))
        return rows

    def on_sale(self, kind: str, doc: Doc | None = None) -> list[Entity]:
        """The plans open to new customers. A document that lists them says they are on sale."""
        found = [e for e in self.by_kind[kind] if self.value(e, "open_to_new_customers")]
        if doc is not None:
            for entity in found:
                self.say(doc, kind, entity, "open_to_new_customers")
        return found

    def describe(self, doc: Doc, kind: str, entity: Entity, agent: bool) -> None:
        """The body shared by an article and an agent note."""
        for name in ("statement", "symptom", "used_for", "charged_when"):
            text = getattr(entity, name, None)
            if text:
                doc.p(("Charged when: " if name == "charged_when" else "") + text)
        if kind == "procedure":
            lines = []
            for step in entity.steps:  # type: ignore[attr-defined]
                who = self.say(doc, kind, entity, f"{step.id}.actioned_by")
                line = f"{step.instruction} (Done by {who}.)"
                if agent and step.tool:
                    line += f" Tool: {self.say(doc, kind, entity, f'{step.id}.tool')}."
                lines.append(line)
            self.say(doc, kind, entity, "step_order")
            doc.h("Steps, in order")
            doc.steps(lines)
            return
        doc.h("Key details" if agent else "At a glance")
        doc.pairs(self.all_pairs(doc, kind, entity))

    # The families of document

    def articles(self) -> Iterator[Doc]:
        for area, kind, entity in self.entities:
            doc = Doc(f"{kind}-{entity.id}", "articles", "html", entity.name)
            doc.p(f"This page is part of {COMPANY} help for {area}.")
            self.describe(doc, kind, entity, agent=False)
            yield doc

    def agent_notes(self) -> Iterator[Doc]:
        for area, kind, entity in self.entities:
            title = f"Agent note: {entity.name}"
            doc = Doc(f"{kind}-{entity.id}", "agent-notes", "markdown", title, audience="agent")
            doc.p(f"Internal quick reference. Area: {area}. Not for sending to customers.")
            self.describe(doc, kind, entity, agent=True)
            yield doc

    def faqs(self) -> Iterator[Doc]:
        for _, kind, entity in self.entities:
            for name in self.fields(entity):
                slug = f"{kind}-{entity.id}-{name.replace('.', '-').replace('_', '-')}"
                last = name.rsplit(".", 1)[-1]
                subject = entity.name
                if "." in name:
                    steps = {step.id: step.instruction for step in entity.steps}  # type: ignore[attr-defined]
                    subject = f'{entity.name}, step "{steps[name.split(".")[0]]}"'
                # A heading and the answer, not a question and the answer: a page whose
                # heading repeats the customer's question is found by its wording alone.
                if last == "step_order":
                    heading = f"{entity.name}: the steps in order"
                elif last == "actioned_by":
                    heading = f"{subject}: who carries this out"
                elif last == "tool":
                    heading = f"{subject}: the agent's tool"
                else:
                    heading = f"{subject}: {label(name)}"
                doc = Doc(slug, "faqs", "text", heading)
                doc.audience = "agent" if last == "tool" else "customer"
                shown = self.say(doc, kind, entity, name)
                doc.p(f"{shown[0].upper() + shown[1:]}.")
                yield doc

    def available_in(self, town: Entity, doc: Doc | None = None) -> list[Entity]:
        plans = {p.id: p for p in self.by_kind["broadband-plan"]}
        fastest = plans[self.value(town, "fastest_broadband_plan")]
        fibre = self.value(town, "full_fibre_available")
        found = [
            p
            for p in self.on_sale("broadband-plan")
            if self.value(p, "download_mbps") <= self.value(fastest, "download_mbps")
            and (fibre or self.value(p, "technology") == "part_fibre")
        ]
        if doc is not None:
            for plan in found:
                self.say(doc, "broadband-plan", plan, "open_to_new_customers")
        return found

    def town_pages(self) -> Iterator[Doc]:
        kind, plan_kind = "coverage-area", "broadband-plan"
        for town in self.by_kind[kind]:
            doc = Doc(f"mobile-{town.id}", "towns", "markdown", f"Mobile coverage in {town.name}")
            doc.p(
                f"{town.name} is in {self.say(doc, kind, town, 'region')}. Our 4G network reaches "
                f"{self.say(doc, kind, town, 'mobile_4g_percent')} of homes in {town.name}, and "
                f"our 5G network reaches {self.say(doc, kind, town, 'mobile_5g_percent')}."
            )
            doc.p("Coverage is measured outdoors. Indoor signal depends on the building.")
            yield doc

            doc = Doc(f"broadband-{town.id}", "towns", "html", f"Broadband in {town.name}")
            fibre = self.say(doc, kind, town, "full_fibre_available")
            fastest = self.say(doc, kind, town, "fastest_broadband_plan")
            doc.p(
                f"Full fibre available in {town.name}: {fibre}. The fastest plan you can order "
                f"in {town.name} is {fastest}."
            )
            doc.h(f"Plans you can order in {town.name}")
            doc.table(
                ["Plan", "Monthly price", "Download speed", "Guaranteed speed", "Contract"],
                [
                    [
                        plan.name,
                        self.say(doc, plan_kind, plan, "monthly_price_pence"),
                        self.say(doc, plan_kind, plan, "download_mbps"),
                        self.say(doc, plan_kind, plan, "guaranteed_download_mbps"),
                        self.say(doc, plan_kind, plan, "contract_months"),
                    ]
                    for plan in self.available_in(town, doc)
                ],
            )
            yield doc

            for plan in self.available_in(town):
                title = f"{plan.name} in {town.name}"
                doc = Doc(f"{plan.id}-in-{town.id}", "town-plans", "html", title)
                doc.p(
                    f"You can order {plan.name} in {town.name}. Full fibre available in "
                    f"{town.name}: {self.say(doc, kind, town, 'full_fibre_available')}."
                )
                doc.pairs(self.all_pairs(doc, plan_kind, plan))
                yield doc

    def region_pages(self) -> Iterator[Doc]:
        kind = "coverage-area"
        towns = sorted(self.by_kind[kind], key=lambda town: town.name)
        for region in sorted({town.region for town in towns}):  # type: ignore[attr-defined]
            slug = region.lower().replace(" ", "-")
            doc = Doc(slug, "regions", "markdown", f"Coverage in {region}")
            doc.table(
                ["Town", "4G", "5G", "Full fibre", "Fastest broadband plan"],
                [
                    [
                        town.name,
                        self.say(doc, kind, town, "mobile_4g_percent"),
                        self.say(doc, kind, town, "mobile_5g_percent"),
                        self.say(doc, kind, town, "full_fibre_available"),
                        self.say(doc, kind, town, "fastest_broadband_plan"),
                    ]
                    for town in towns
                    if self.say(doc, kind, town, "region") == region
                ],
            )
            # Only the towns in this region are stated.
            for town in towns:
                if town.region != region:  # type: ignore[attr-defined]
                    del doc.stated[f"{kind}.{town.id}.region"]
            yield doc

    def country_pages(self) -> Iterator[Doc]:
        zones, rates = self.by_kind["roaming-zone"], self.by_kind["call-rate"]
        countries = sorted({c for group in (*zones, *rates) for c in group.countries})  # type: ignore[attr-defined]
        for country in countries:
            slug = country.lower().replace(" ", "-")
            for zone in zones:
                if country not in zone.countries:  # type: ignore[attr-defined]
                    continue
                title = f"Using your phone in {country}"
                doc = Doc(f"roaming-{slug}", "countries", "markdown", title)
                self.say(doc, "roaming-zone", zone, "countries", part=[country])
                doc.p(
                    f"{country} is in roaming {zone.name}. Using your phone there costs "
                    f"{self.say(doc, 'roaming-zone', zone, 'daily_rate_pence')} a day, and the "
                    "fair use limit on data is "
                    f"{self.say(doc, 'roaming-zone', zone, 'fair_use_data_gb')} a month."
                )
                doc.h(f"Is {zone.name} included in my plan?")
                rows = []
                for plan in self.on_sale("plan", doc):
                    included = self.value(plan, "included_roaming_zones")
                    self.say(doc, "plan", plan, "included_roaming_zones", part=[zone.id])
                    rows.append([plan.name, "included" if zone.id in included else "daily rate"])
                doc.table(["Plan", f"Roaming in {country}"], rows)
                passes = [
                    a for a in self.by_kind["add-on"] if self.value(a, "roaming_zone") == zone.id
                ]
                for add_on in passes:
                    self.say(doc, "add-on", add_on, "roaming_zone")
                    doc.p(
                        f"{add_on.name} covers {country} for "
                        f"{self.say(doc, 'add-on', add_on, 'valid_days')} and costs "
                        f"{self.say(doc, 'add-on', add_on, 'price_pence')}."
                    )
                yield doc
            for rate in rates:
                if country not in rate.countries:  # type: ignore[attr-defined]
                    continue
                doc = Doc(f"calling-{slug}", "countries", "html", f"Calling {country} from the UK")
                self.say(doc, "call-rate", rate, "countries", part=[country])
                doc.p(
                    f"{country} is in the {rate.name} group for international calls. A call from "
                    f"the UK costs {self.say(doc, 'call-rate', rate, 'pence_per_minute')} a "
                    f"minute and a text costs {self.say(doc, 'call-rate', rate, 'pence_per_text')}."
                )
                doc.p(
                    "Plans with these calls included: "
                    f"{self.say(doc, 'call-rate', rate, 'included_in_plans')}."
                )
                yield doc

    def comparisons(self) -> Iterator[Doc]:
        groups = (
            ("plan", self.on_sale("plan")),
            ("broadband-plan", self.on_sale("broadband-plan")),
            ("device", self.by_kind["device"]),
        )
        for kind, entities in groups:
            for a, b in itertools.combinations(entities, 2):
                doc = Doc(f"{a.id}-vs-{b.id}", "comparisons", "markdown", f"{a.name} or {b.name}?")
                left, right = self.all_pairs(doc, kind, a), self.all_pairs(doc, kind, b)
                doc.table(
                    ["", a.name, b.name],
                    [[n.capitalize(), x, y] for (n, x), (_, y) in zip(left, right, strict=True)],
                )
                yield doc

    def bundles(self) -> Iterator[Doc]:
        for device, plan in itertools.product(self.by_kind["device"], self.on_sale("plan")):
            title = f"{device.name} on {plan.name}"
            doc = Doc(f"{device.id}-on-{plan.id}", "bundles", "html", title)
            self.say(doc, "plan", plan, "open_to_new_customers")
            doc.p(f"You can order the {device.name} with {plan.name} today.")
            phone = self.value(device, "monthly_instalment_pence")
            airtime = self.value(plan, "monthly_price_pence")
            doc.p(
                f"The {device.name} costs {self.say(doc, 'device', device, 'upfront_price_pence')} "
                f"upfront, then {self.say(doc, 'device', device, 'monthly_instalment_pence')} a "
                f"month for {self.say(doc, 'device', device, 'instalment_months')}. "
                f"{plan.name} costs {self.say(doc, 'plan', plan, 'monthly_price_pence')} a month "
                f"with a data allowance of {self.say(doc, 'plan', plan, 'data_gb')}. Together "
                f"that is {money(phone + airtime)} a month while the phone is being paid off."
            )
            doc.p(
                f"Phone network: {self.say(doc, 'device', device, 'network')}. Plan network: "
                f"{self.say(doc, 'plan', plan, 'network')}. The phone agreement is separate from "
                "the plan."
            )
            yield doc

    def offers(self) -> Iterator[Doc]:
        plans = {p.id: ("plan", p) for p in self.by_kind["plan"]}
        plans |= {p.id: ("broadband-plan", p) for p in self.by_kind["broadband-plan"]}
        for promotion in self.by_kind["promotion"]:
            for plan_id in self.value(promotion, "applies_to"):
                kind, plan = plans[plan_id]
                title = f"{promotion.name}: {plan.name}"
                doc = Doc(f"{promotion.id}-{plan.id}", "offers", "html", title)
                self.say(doc, "promotion", promotion, "applies_to", part=[plan_id])
                price = self.value(plan, "monthly_price_pence")
                discount = self.value(promotion, "monthly_discount_pence")
                doc.p(
                    f"{plan.name} is normally {self.say(doc, kind, plan, 'monthly_price_pence')} "
                    f"a month. With {promotion.name} you save "
                    f"{self.say(doc, 'promotion', promotion, 'monthly_discount_pence')} a month "
                    f"for {self.say(doc, 'promotion', promotion, 'discount_months')}, so you pay "
                    f"{money(price - discount)} a month during the offer."
                )
                doc.pairs(self.all_pairs(doc, "promotion", promotion, skip=("applies_to",)))
                yield doc
        for kind, name in (("add-on", "eligible_plans"), ("extra", "available_with")):
            for item in self.by_kind[kind]:
                for plan_id in self.value(item, name):
                    plan_kind, plan = plans[plan_id]
                    title = f"{item.name} with {plan.name}"
                    doc = Doc(f"{item.id}-with-{plan.id}", "offers", "markdown", title)
                    self.say(doc, kind, item, name, part=[plan_id])
                    doc.p(
                        f"You can add {item.name} to {plan.name}, which costs "
                        f"{self.say(doc, plan_kind, plan, 'monthly_price_pence')} a month."
                    )
                    doc.pairs(self.all_pairs(doc, kind, item, skip=(name,)))
                    yield doc

    def terms(self) -> Iterator[Doc]:
        for facts in self.areas:
            title = f"Terms and conditions: {facts.area}"
            doc = Doc(facts.area, "terms", "markdown", title)
            doc.p(f"These terms apply to {COMPANY} {facts.area} services.")
            for number, policy in enumerate(facts.policies, 1):
                doc.h(f"{number}. {policy.name}")
                doc.p(policy.statement)
                doc.pairs(self.all_pairs(doc, "policy", policy))
            if facts.fees:
                doc.h("Fees")
                doc.table(
                    ["Fee", "Amount", "Charged when"],
                    [
                        [fee.name, self.say(doc, "fee", fee, "amount_pence"), fee.charged_when]
                        for fee in facts.fees
                    ],
                )
            yield doc

    def price_guides(self) -> Iterator[Doc]:
        def guide(slug: str, title: str, kind: str, entities: list[Entity]) -> Doc:
            doc = Doc(slug, "price-guides", "pdf", f"{COMPANY} price guide: {title}")
            doc.p("All prices include VAT.")
            names = [n for n in self.fields(entities[0]) if n != "open_to_new_customers"]
            if "open_to_new_customers" in self.fields(entities[0]):
                doc.p("Every plan listed here is open to new customers.")
                for entity in entities:
                    self.say(doc, kind, entity, "open_to_new_customers")
            rows = [[e.name, *(self.say(doc, kind, e, n) for n in names)] for e in entities]
            doc.table(["Name", *(label(n).capitalize() for n in names)], rows)
            return doc

        yield guide("mobile-plans", "mobile plans", "plan", self.on_sale("plan"))
        yield guide(
            "broadband-plans", "home broadband", "broadband-plan", self.on_sale("broadband-plan")
        )
        yield guide("broadband-extras", "broadband extras", "extra", self.by_kind["extra"])
        yield guide("fees", "fees", "fee", self.by_kind["fee"])
        brands = sorted({d.brand for d in self.by_kind["device"]})  # type: ignore[attr-defined]
        for brand in brands:
            phones = [d for d in self.by_kind["device"] if d.brand == brand]  # type: ignore[attr-defined]
            yield guide(f"phones-{brand.lower()}", f"{brand} phones", "device", phones)

        doc = Doc("roaming", "price-guides", "pdf", f"{COMPANY} price guide: roaming")
        rows = []
        for zone in self.by_kind["roaming-zone"]:
            self.say(doc, "roaming-zone", zone, "countries")
            rate = self.say(doc, "roaming-zone", zone, "daily_rate_pence")
            limit = self.say(doc, "roaming-zone", zone, "fair_use_data_gb")
            rows += [[country, zone.name, rate, limit] for country in zone.countries]  # type: ignore[attr-defined]
        doc.table(["Country", "Zone", "Daily rate", "Fair use data"], sorted(rows))
        yield doc

        doc = Doc(
            "international-calls", "price-guides", "pdf", f"{COMPANY} price guide: calls abroad"
        )
        rows = []
        for group in self.by_kind["call-rate"]:
            self.say(doc, "call-rate", group, "countries")
            minute = self.say(doc, "call-rate", group, "pence_per_minute")
            text = self.say(doc, "call-rate", group, "pence_per_text")
            rows += [[country, group.name, minute, text] for country in group.countries]  # type: ignore[attr-defined]
        doc.table(["Country", "Group", "Per minute", "Per text"], sorted(rows))
        yield doc

    def announcements(self) -> Iterator[Doc]:
        for _, kind, entity in self.entities:
            for change in entity.changes:
                new = value_on(entity, change.field, change.changed_on)
                slug = f"{entity.id}-{change.field.replace('_', '-')}-{change.changed_on}"
                title = f"{entity.name}: {label(change.field)} changes on {long_date(change.changed_on)}"
                doc = Doc(slug, "announcements", "markdown", title)
                doc.p(
                    f"From {long_date(change.changed_on)}, the {label(change.field)} of "
                    f"{entity.name} changes from {self.show(change.field, change.previous_value)} "
                    f"to {self.show(change.field, new)}. {change.reason}."
                )
                doc.stated[f"{kind}.{entity.id}.{change.field}"] = (new, None)
                doc.mentions.append((f"{kind}.{entity.id}.{change.field}", change.previous_value))
                yield doc

    def docs(self) -> dict[str, Doc]:
        families = (
            self.articles(),
            self.agent_notes(),
            self.faqs(),
            self.town_pages(),
            self.region_pages(),
            self.country_pages(),
            self.comparisons(),
            self.bundles(),
            self.offers(),
            self.terms(),
            self.price_guides(),
        )
        found: dict[str, Doc] = {}
        for doc in itertools.chain(*families):
            key = f"{doc.family}/{doc.slug}"
            if key in found:
                raise ValueError(f"Two documents share the id {key}")
            found[key] = doc
        return found


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(facts_dir: Path, out_dir: Path, seed: int = DEFAULT_SEED) -> dict:
    """Write the documents and their manifest into out_dir, and return a summary."""
    areas = load_all(facts_dir)
    today = areas[0].as_of
    change_days = sorted(
        {c.changed_on for facts in areas for _, entity in facts.entities() for c in entity.changes}
    )
    current_site = Site(areas, today)
    truth = {atom.id: atom.value for facts in areas for atom in facts.atoms()}

    # (document, the day it describes, the first day it was wrong or None if it is current)
    versions: list[tuple[Doc, dt.date, dt.date | None]] = [
        (doc, today, None) for doc in current_site.docs().values()
    ]
    versions += [(doc, today, None) for doc in current_site.announcements()]
    seen = {f"{doc.family}/{doc.slug}": {doc.fingerprint()} for doc, _, _ in versions}
    for changed_on in reversed(change_days):
        day = changed_on - dt.timedelta(days=1)
        for key, doc in Site(areas, day).docs().items():
            if doc.fingerprint() not in seen.setdefault(key, set()):
                seen[key].add(doc.fingerprint())
                versions.append((doc, day, changed_on))

    docs_dir = out_dir / "docs"
    if docs_dir.exists():
        shutil.rmtree(docs_dir)
    records: list[dict[str, Any]] = []
    for doc, day, wrong_from in versions:
        stale = wrong_from is not None
        # The suffix keeps versions of a page apart without the name saying which is stale.
        version = hashlib.sha256(f"{doc.family}/{doc.slug}@{day}".encode()).hexdigest()[:6]
        doc_id = f"{doc.family}/{doc.slug}-{version}"
        rng = random.Random(f"{seed}:{doc_id}")
        if stale:
            dated = rng.random() < SHARE_OF_STALE_PAGES_WITH_A_DATE
            shown_date = day - dt.timedelta(days=rng.randrange(0, 20))
        else:
            dated = doc.format == "pdf" or rng.random() < 0.3
            shown_date = today - dt.timedelta(days=rng.randrange(0, 60))
        if doc.family == "announcements":
            dated, shown_date = True, dt.date.fromisoformat(doc.slug[-10:]) - dt.timedelta(days=31)
        word = "Published" if doc.family == "announcements" else "Last updated"
        note = f"{word} {long_date(shown_date)}" if dated or doc.format == "pdf" else None
        path = docs_dir / f"{doc_id}.{EXTENSIONS[doc.format]}"
        path.parent.mkdir(parents=True, exist_ok=True)
        if doc.format == "pdf":
            write_pdf(doc, note, path)
        else:
            render = {"html": as_html, "markdown": as_markdown, "text": as_text}[doc.format]
            path.write_text(render(doc, note), encoding="utf-8")
        records.append(
            {
                "doc_id": doc_id,
                "path": str(path.relative_to(out_dir)),
                "family": doc.family,
                "format": doc.format,
                "title": doc.title,
                "audience": doc.audience,
                "status": "stale" if stale else "current",
                "describes_day": day.isoformat(),
                "shows_date": shown_date.isoformat() if note else None,
                "states": [
                    {
                        "atom": atom,
                        "value": value,
                        "true_today": value == truth[atom],
                        "part": part,
                    }
                    for atom, (value, part) in sorted(doc.stated.items())
                ],
                "mentions_earlier": [{"atom": a, "value": v} for a, v in doc.mentions],
                "sha256": file_hash(path),
            }
        )
    records.sort(key=lambda record: record["doc_id"])
    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def count(key: str) -> dict[str, int]:
        values = sorted({record[key] for record in records})
        return {value: sum(1 for record in records if record[key] == value) for value in values}

    digest = hashlib.sha256()
    for record in records:
        digest.update(f"{record['doc_id']}:{record['sha256']}\n".encode())
    stated_today = {
        s["atom"]
        for r in records
        if r["status"] == "current"
        for s in r["states"]
        if s["true_today"]
    }
    summary = {
        "seed": seed,
        "facts_as_of": today.isoformat(),
        "facts_sha256": facts_hash(facts_dir),
        "content_sha256": digest.hexdigest(),
        "documents": len(records),
        "by_status": count("status"),
        "by_family": count("family"),
        "by_format": count("format"),
        "stale_documents_showing_a_date": sum(
            1 for r in records if r["status"] == "stale" and r["shows_date"]
        ),
        "atoms": len(truth),
        "atoms_stated_by_a_current_document": len(stated_today),
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--out", type=data_path, default="data/kb")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    print(json.dumps(build(args.facts, args.out, args.seed), indent=2))


if __name__ == "__main__":
    main()
