"""The knowledge base is repeatable, and its answer key matches what the documents say."""

import hashlib
import html
import json
import re
from pathlib import Path

import pdfplumber
import pytest

from chihozhwagroup.facts import load_all
from chihozhwagroup.kb import Site, build, label, money
from chihozhwagroup.tools import ToolSpec

FACTS = Path(__file__).parent.parent / "facts"


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> tuple[Path, dict]:
    out = tmp_path_factory.mktemp("kb")
    return out, build(FACTS, out, seed=5)


@pytest.fixture(scope="module")
def records(built) -> list[dict]:
    lines = (built[0] / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.fixture(scope="module")
def areas():
    return load_all(FACTS)


@pytest.fixture(scope="module")
def truth(areas) -> dict:
    return {atom.id: atom.value for facts in areas for atom in facts.atoms()}


def read(root: Path, record: dict) -> str:
    """The text of a document as a reader sees it, with the markup removed."""
    path = root / record["path"]
    if record["format"] == "pdf":
        with pdfplumber.open(path) as pdf:
            text = "\n".join(page.extract_text() for page in pdf.pages)
    else:
        text = path.read_text(encoding="utf-8")
    if record["format"] == "html":
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"\s+", " ", text)


# Repeatable


def test_same_seed_gives_the_same_files(built, tmp_path):
    again = build(FACTS, tmp_path, seed=5)
    assert again["content_sha256"] == built[1]["content_sha256"]


def test_manifest_hashes_match_the_files(built, records):
    for record in records:
        data = (built[0] / record["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == record["sha256"]
    files = [path for path in (built[0] / "docs").rglob("*") if path.is_file()]
    assert len(files) == len(records) == built[1]["documents"]


def test_there_are_at_least_3000_documents_in_four_formats(built):
    assert built[1]["documents"] >= 3000
    assert set(built[1]["by_format"]) == {"html", "markdown", "pdf", "text"}


# The answer key


def test_every_fact_is_stated_by_a_current_document(records, truth):
    stated = {
        s["atom"]
        for record in records
        if record["status"] == "current"
        for s in record["states"]
        if s["true_today"] and s["part"] is None
    }
    assert stated == set(truth)


def test_the_answer_key_agrees_with_the_facts(records, truth):
    for record in records:
        assert record["states"], record["doc_id"]
        for s in record["states"]:
            assert s["true_today"] == (s["value"] == truth[s["atom"]])


def test_a_current_document_states_nothing_out_of_date(records):
    for record in records:
        if record["status"] == "current":
            assert all(s["true_today"] for s in record["states"]), record["doc_id"]


def test_a_stale_document_states_a_recorded_earlier_value(records, areas):
    earlier = {
        (f"{kind}.{entity.id}.{change.field}", json.dumps(change.previous_value))
        for facts in areas
        for kind, entity in facts.entities()
        for change in entity.changes
    }
    stale = [record for record in records if record["status"] == "stale"]
    assert stale
    for record in stale:
        wrong = [s for s in record["states"] if not s["true_today"]]
        assert wrong, record["doc_id"]
        for s in wrong:
            assert (s["atom"], json.dumps(s["value"])) in earlier


def test_every_recorded_change_has_a_stale_document_and_an_announcement(records, areas):
    stale_values = {
        (s["atom"], json.dumps(s["value"]))
        for record in records
        if record["status"] == "stale"
        for s in record["states"]
    }
    announced = {s["atom"] for r in records if r["family"] == "announcements" for s in r["states"]}
    changes = [
        (f"{kind}.{entity.id}.{change.field}", change)
        for facts in areas
        for kind, entity in facts.entities()
        for change in entity.changes
    ]
    assert len(changes) == 18
    for atom, change in changes:
        assert (atom, json.dumps(change.previous_value)) in stale_values
        assert atom in announced


def test_every_stated_value_appears_in_the_text(built, records, areas):
    site = Site(areas, areas[0].as_of)
    entities = {f"{kind}.{entity.id}": entity for _, kind, entity in site.entities}
    checked = 0
    for record in records:
        text = read(built[0], record)
        for s in record["states"]:
            kind, entity_id, name = s["atom"].split(".", 2)
            entity = entities[f"{kind}.{entity_id}"]
            # A page that lists a plan as on sale says so in words, not as a yes or no.
            if s["part"] is not None or name in ("step_order", "open_to_new_customers"):
                continue
            if isinstance(s["value"], list):
                shown = [site.names.get(item, item) for item in s["value"]]
            else:
                shown = [site.show(name, s["value"], entity)]
            for piece in shown:
                assert piece.casefold() in text.casefold(), (record["doc_id"], s["atom"], piece)
                checked += 1
    assert checked > 10_000


def test_a_price_is_never_shown_as_a_bare_number(areas):
    site = Site(areas, areas[0].as_of)
    prices = [
        (atom.id, site.show(atom.id, atom.value))
        for facts in areas
        for atom in facts.atoms()
        if "pence" in atom.id.rsplit(".", 1)[-1] and isinstance(atom.value, int)
    ]
    assert len(prices) > 100
    assert {atom.rsplit(".", 1)[-1] for atom, _ in prices} >= {
        "pence_per_minute",
        "pence_per_text",
        "amount_pence_per_day",
    }
    for atom, shown in prices:
        assert shown == "free" or shown.startswith("£") or shown.endswith("p"), (atom, shown)
    assert label("policy.broadband-outage-compensation.amount_pence_per_day") == "amount per day"
    # A count in a period keeps the period, and a length of time still loses its unit.
    assert label("policy.home-move.free_moves_per_12_months") == "free moves per 12 months"
    assert label("plan.mobile-core.minimum_term_months") == "minimum term"


def test_a_call_price_carries_its_unit_in_every_document_that_states_it(built, records):
    stated = 0
    for record in records:
        rates = [s for s in record["states"] if s["atom"].endswith(".pence_per_minute")]
        if not rates:
            continue
        text = read(built[0], record)
        for s in rates:
            assert money(s["value"]).casefold() in text.casefold(), (record["doc_id"], s["atom"])
            stated += 1
    assert stated > 50


def test_steps_are_listed_in_the_order_the_facts_give(built, records, areas):
    procedures = {p.id: p for facts in areas for p in facts.procedures}
    found = 0
    for record in records:
        for s in record["states"]:
            if s["atom"].endswith(".step_order"):
                text = read(built[0], record)
                steps = procedures[s["atom"].split(".")[1]].steps
                places = [text.find(step.instruction.rstrip(".")) for step in steps]
                assert -1 not in places, record["doc_id"]
                assert places == sorted(places)
                found += 1
    assert found >= 3 * len(procedures)


# Mess, on purpose


def test_the_file_name_does_not_say_whether_a_document_is_stale(records):
    for record in records:
        assert re.fullmatch(
            r"docs/[a-z-]+/[a-z0-9-]+-[0-9a-f]{6}\.(html|md|txt|pdf)", record["path"]
        )
        assert "archive" not in record["path"]
    current = {r["path"].rsplit("-", 1)[0] for r in records if r["status"] == "current"}
    stale = {r["path"].rsplit("-", 1)[0] for r in records if r["status"] == "stale"}
    assert current & stale


def test_some_stale_documents_show_no_date(records):
    stale = [r for r in records if r["status"] == "stale" and r["format"] != "pdf"]
    dated = sum(1 for r in stale if r["shows_date"])
    assert 0.5 < dated / len(stale) < 0.7
    for record in stale:
        if record["shows_date"]:
            assert record["shows_date"] <= record["describes_day"]


def test_the_same_fact_is_stated_in_several_families(records):
    families: dict[str, set[str]] = {}
    for record in records:
        if record["status"] == "current":
            for s in record["states"]:
                families.setdefault(s["atom"], set()).add(record["family"])
    # Tool names are kept out of customer documents, so they have only two homes.
    for atom, found in families.items():
        assert len(found) >= (2 if atom.endswith(".tool") else 3), atom
    assert len(families["plan.mobile-core.monthly_price_pence"]) >= 6


def test_price_guide_tables_can_be_read_back(built, records):
    (record,) = [
        r
        for r in records
        if r["doc_id"].startswith("price-guides/mobile-plans-") and r["status"] == "current"
    ]
    with pdfplumber.open(built[0] / record["path"]) as pdf:
        table = pdf.pages[0].extract_tables()[0]
    assert table[0][:3] == ["Name", "Monthly price", "Data allowance"]
    rows = {row[0]: row for row in table[1:]}
    assert rows["Mobile Core"][1:3] == ["£15.50", "25 GB"]
    assert "Mobile Starter" not in rows


# Who sees what


def test_tool_names_appear_only_in_documents_for_agents(built, records):
    from chihozhwagroup.api import tool_specs

    names = [spec.name for spec in tool_specs() if isinstance(spec, ToolSpec)]
    for record in records:
        if record["audience"] == "customer":
            text = read(built[0], record)
            assert not any(name in text for name in names), record["doc_id"]
    assert any(record["audience"] == "agent" for record in records)
