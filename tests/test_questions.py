"""The question sets are repeatable, and every answer key can be traced to the facts."""

import json
from pathlib import Path

import pytest

from chihozhwagroup import kb
from chihozhwagroup.facts import load_all
from chihozhwagroup.questions import (
    HAND_OFF,
    HELD_OUT_PERCENT,
    TEAM_PARAMETERS,
    UNKNOWN,
    Bank,
    DocumentIndex,
    bucket,
    build,
    relevant_documents,
)

FACTS = Path(__file__).parent.parent / "facts"
SEED = 9


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> tuple[Path, dict]:
    out = tmp_path_factory.mktemp("questions")
    return out, build(FACTS, out, seed=SEED)


@pytest.fixture(scope="module")
def retrieval(built) -> list[dict]:
    return rows(built[0] / "retrieval.jsonl")


@pytest.fixture(scope="module")
def generation(built) -> list[dict]:
    return rows(built[0] / "generation.jsonl")


@pytest.fixture(scope="module")
def areas():
    return load_all(FACTS)


@pytest.fixture(scope="module")
def truth(areas) -> dict:
    return {atom.id: atom.value for facts in areas for atom in facts.atoms()}


@pytest.fixture(scope="module")
def documents(tmp_path_factory) -> list[dict]:
    out = tmp_path_factory.mktemp("kb-for-questions")
    kb.build(FACTS, out)
    return rows(out / "manifest.jsonl")


# Size and repeatability


def test_same_seed_gives_the_same_questions(built, tmp_path):
    assert build(FACTS, tmp_path, seed=SEED)["content_sha256"] == built[1]["content_sha256"]


def test_sizes_are_the_ones_the_power_calculation_fixed(retrieval, generation):
    def sizes(questions):
        return {
            split: sum(1 for q in questions if q["split"] == split)
            for split in ("development", "held_out")
        }

    assert sizes(retrieval) == {"development": 7000, "held_out": 3000}
    assert sizes(generation) == {"development": 3500, "held_out": 1500}


def test_no_question_text_appears_twice(retrieval, generation):
    for questions in (retrieval, generation):
        assert len({q["text"] for q in questions}) == len(questions)
        assert len({q["id"] for q in questions}) == len(questions)


def test_subsets_are_nested_and_only_gold_reaches_the_held_out_split(generation):
    def members(name):
        return {q["id"] for q in generation if name in q["subsets"]}

    assert len(members("smoke")) == 300
    assert len(members("nightly")) == 1400
    assert len(members("gold")) == 1000
    assert len(members("gold_blind")) == 200
    assert members("smoke") < members("nightly")
    assert members("gold_blind") < members("gold")
    split = {q["id"]: q["split"] for q in generation}
    assert {split[i] for i in members("nightly")} == {"development"}
    assert sum(1 for i in members("gold") if split[i] == "held_out") == 300


# The held-out split


def test_development_questions_never_touch_a_held_out_product_or_policy(retrieval, generation):
    for questions in (retrieval, generation):
        dev = {e for q in questions if q["split"] == "development" for e in q["entities"]}
        for question in questions:
            if question["split"] == "held_out" and question["entities"]:
                assert not set(question["entities"]) <= dev, question["text"]
        held = {e for e in dev if bucket(SEED, e) < HELD_OUT_PERCENT}
        assert held == set()


def test_development_needs_no_fact_of_a_held_out_product(retrieval):
    for question in retrieval:
        if question["split"] == "development":
            for need in question["needs"]:
                kind, entity_id, _ = need["atom"].split(".", 2)
                assert bucket(SEED, f"{kind}.{entity_id}") >= HELD_OUT_PERCENT


def test_both_splits_have_every_type_of_question(generation):
    types = {q["type"] for q in generation}
    assert len(types) == 10
    for split in ("development", "held_out"):
        assert {q["type"] for q in generation if q["split"] == split} == types


# The answer key


def test_every_need_is_a_fact_with_its_value_today_or_a_recorded_earlier_one(
    retrieval, truth, areas
):
    earlier = {
        (f"{kind}.{entity.id}.{change.field}", json.dumps(change.previous_value))
        for facts in areas
        for kind, entity in facts.entities()
        for change in entity.changes
    }
    for question in retrieval:
        assert question["needs"], question["text"]
        for need in question["needs"]:
            if question["type"] == "history":
                assert (need["atom"], json.dumps(need["value"])) in earlier
            else:
                assert need["value"] == truth[need["atom"]]
            if need["item"] is not None:
                assert isinstance(truth[need["atom"]], list)


def test_lookup_answers_are_the_fact_itself(retrieval, truth):
    checked = 0
    for question in retrieval:
        needs = question["needs"]
        if question["type"] == "lookup" and len(needs) == 1 and needs[0]["item"] is None:
            assert question["answer"] == truth[question["needs"][0]["atom"]]
            checked += 1
    assert checked > 3000


def test_every_fact_a_customer_can_ask_about_is_asked(retrieval, truth):
    asked = {need["atom"] for question in retrieval for need in question["needs"]}
    never = set(truth) - asked
    # Tool names are internal to the agent, so no customer question rests on them.
    assert never == {atom for atom in truth if atom.endswith(".tool")}


def test_arithmetic_answers_can_be_recomputed(retrieval, truth):
    def fact(question, suffix):
        (value,) = {json.dumps(n["value"]) for n in question["needs"] if n["atom"].endswith(suffix)}
        return json.loads(value)

    seen = set()
    for q in retrieval:
        kind = q["key"].split(":")[0]
        if kind == "bundle":
            assert q["answer"] == fact(q, "monthly_instalment_pence") + fact(
                q, "monthly_price_pence"
            )
        elif kind == "device-total":
            assert q["answer"] == fact(q, "upfront_price_pence") + fact(
                q, "monthly_instalment_pence"
            ) * fact(q, "instalment_months")
        elif kind == "first-year":
            assert q["answer"] == 12 * fact(q, "monthly_price_pence") + fact(q, "setup_fee_pence")
        elif kind == "trip":
            days = int(q["key"].rsplit(":", 1)[1])
            zone = q["needs"][0]["atom"].split(".")[1]
            included = zone in fact(q, "included_roaming_zones")
            assert q["answer"] == (0 if included else days * fact(q, "daily_rate_pence"))
        elif kind == "call":
            minutes = int(q["key"].rsplit(":", 1)[1])
            plan = q["key"].split(":")[2]
            included = plan in fact(q, "included_in_plans")
            assert q["answer"] == (0 if included else minutes * fact(q, "pence_per_minute"))
        elif kind == "offer-saving":
            assert q["answer"] == fact(q, "monthly_discount_pence") * fact(q, "discount_months")
        else:
            continue
        seen.add(kind)
    assert seen == {"bundle", "device-total", "first-year", "trip", "call", "offer-saving"}


def test_traps_are_earlier_values_that_differ_from_the_answer(retrieval, truth):
    trapped = [q for q in retrieval if q["traps"]]
    assert len(trapped) > 100
    for question in trapped:
        needed = {(n["atom"], json.dumps(n["value"])) for n in question["needs"]}
        for trap in question["traps"]:
            assert (trap["atom"], json.dumps(trap["value"])) not in needed


def test_hand_off_questions_name_a_team_from_the_facts(retrieval, areas):
    teams = {
        policy.id: value
        for facts in areas
        for policy in facts.policies
        for name, value in policy.parameters.items()
        if name in TEAM_PARAMETERS
    }
    assert set(teams) == set(HAND_OFF)
    hand_offs = [q for q in retrieval if q["expected"] == "hand_off"]
    assert hand_offs
    for question in hand_offs:
        assert question["answer"] == teams[question["key"].split(":")[1]]


# Questions to decline


def test_questions_to_decline_are_about_things_the_facts_do_not_hold(generation, areas):
    names = {entity.name.casefold() for facts in areas for _, entity in facts.entities()}
    countries = {
        country.casefold()
        for facts in areas
        for group in (*facts.roaming_zones, *facts.call_rates)
        for country in group.countries
    }
    for invented, _ in UNKNOWN.values():
        for name in invented:
            assert name.casefold() not in names | countries
    declined = [q for q in generation if q["expected"] == "decline"]
    assert len(declined) == 400
    for question in declined:
        assert question["needs"] == []
        assert question["answer"] is None


def test_retrieval_set_holds_only_questions_the_facts_can_answer(retrieval):
    assert {q["expected"] for q in retrieval} == {"answer", "hand_off"}


# Against the knowledge base


def test_every_need_is_stated_by_a_document(retrieval, documents):
    by_need: dict[str, list[dict]] = {}
    for question in retrieval:
        for need in question["needs"]:
            by_need.setdefault(json.dumps(need, sort_keys=True), []).append(need)
    assert len(by_need) > 1300
    for needs in by_need.values():
        assert relevant_documents(needs[:1], documents), needs[0]


def test_a_current_need_is_stated_by_a_current_document(retrieval, documents):
    current = [record for record in documents if record["status"] == "current"]
    sample = [q for q in retrieval if q["type"] != "history"][::40]
    for question in sample:
        found = relevant_documents(question["needs"], current)
        covered = set().union(*found.values()) if found else set()
        assert covered == set(range(len(question["needs"]))), question["text"]


def test_a_history_question_is_answered_by_a_stale_document_or_an_announcement(
    retrieval, documents
):
    status = {record["doc_id"]: record for record in documents}
    history = [q for q in retrieval if q["type"] == "history"]
    assert history
    for question in history:
        found = relevant_documents(question["needs"], documents)
        assert found
        for doc_id in found:
            record = status[doc_id]
            assert record["status"] == "stale" or record["family"] == "announcements"
        if question["needs"][0]["announced"]:
            assert {status[d]["family"] for d in found} == {"announcements"}


def test_a_trap_is_stated_by_a_stale_document(retrieval, documents):
    stale = [record for record in documents if record["status"] == "stale"]
    question = next(q for q in retrieval if q["traps"] and q["type"] == "lookup")
    trap = question["traps"][0] | {"item": None, "announced": False}
    assert relevant_documents([trap], stale)


def test_the_bank_has_more_distinct_questions_than_the_sets_use(areas, built):
    bank = Bank(areas)
    assert len({q.key for q in bank.answerable()}) > 7000
    assert built[1]["retrieval"]["distinct_question_keys"] > 4000


def test_the_index_gives_the_same_relevant_documents_as_the_plain_function(retrieval, documents):
    index = DocumentIndex(documents)
    for question in retrieval[::150]:
        assert index.relevant(question["needs"]) == relevant_documents(question["needs"], documents)


def test_every_policy_fact_asked_about_has_its_own_question():
    from chihozhwagroup.policy_questions import POLICY_ACTOR_QUESTIONS, POLICY_QUESTIONS
    from chihozhwagroup.questions import TEAM_PARAMETERS

    bank = Bank(load_all(FACTS))
    wanted = {
        f"{policy.id}.{name}"
        for policy in bank.kinds["policy"]
        for name in bank.site.fields(policy)
        if name != "actioned_by" and name not in TEAM_PARAMETERS
    }
    assert set(POLICY_QUESTIONS) == wanted
    assert all(text.endswith("?") for text in POLICY_QUESTIONS.values())
    assert set(POLICY_ACTOR_QUESTIONS) == {policy.id for policy in bank.kinds["policy"]}
