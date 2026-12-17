"""The answering questions put to the support app's agent, with a stand-in for the model."""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import pytest
import sqlalchemy as sa
from pg import requires_postgres, scratch, seeded_world
from standin import FACTS, MODEL, VERIFY, NoPages, OnePage, assembled, model, reply

from chihozhwagroup import answering, assembly, baseline, db, harness, provenance
from chihozhwagroup.conversation import MAX_STEPS
from chihozhwagroup.questions import DocumentIndex
from chihozhwagroup.retrieval import Hit

PRICE = {"atom": "plan.mobile-core.monthly_price_pence", "value": 1600}
# Two invented pages: one states the price the question needs, the other does not.
PAGES = [
    {"path": "docs/plans/mobile-core.txt", "text": "Mobile Core costs £16 a month.", "states": [PRICE]},
    {"path": "docs/plans/other.txt", "text": "Mobile Lite has 5 GB of data.", "states": []},
]  # fmt: skip
HOLDER, OTHER = PAGES[0]["path"], PAGES[1]["path"]


def record(page: dict) -> dict:
    stated = [s | {"part": None, "true_today": True} for s in page["states"]]
    held = {"sha256": assembly.sha256(page["text"]), "states": stated, "mentions_earlier": []}
    return {"doc_id": Path(page["path"]).stem, "path": page["path"]} | held


RELEVANCE = DocumentIndex([record(page) | {"doc_id": page["path"]} for page in PAGES])


def question(**changes) -> dict:
    base = {
        "id": "q-1",
        "key": "k-1",
        "text": "How much is Mobile Core a month?",
        "type": "lookup",
        "split": "development",
        "subsets": ["smoke"],
        "expected": "answer",
        "answer": 1600,
        "answer_text": "£16",
        "needs": [PRICE | {"item": None, "announced": False}],
    }
    return base | changes


class ByQuery:
    """A search that finds the page named for each query, and nothing for any other."""

    def __init__(self, found: dict[str, list[Hit]]) -> None:
        self.found = found

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return self.found.get(query, [])


def search(query: str) -> dict:
    return {"action": "search", "query": query}


@pytest.fixture(scope="module")
def template():
    url = seeded_world(customers=40, seed=5)
    engine = db.make_engine(url, schema="kb")
    with engine.begin() as connection:
        connection.execute(
            sa.insert(db.documents),
            [
                {
                    "doc_id": made["doc_id"],
                    "path": made["path"],
                    "format": "text",
                    "body": page["text"].encode(),
                    "text": page["text"],
                    "sha256": made["sha256"],
                }
                for page, made in ((page, record(page)) for page in PAGES)
            ],
        )
    engine.dispose()
    yield url
    db.drop_database(url)


@pytest.fixture
def world(template):
    with scratch(template) as url:
        yield url


@pytest.fixture
def kb_dir(tmp_path) -> Path:
    """The folder of the two pages the database holds, with its manifests."""
    out = tmp_path / "kb"
    out.mkdir()
    lines = [json.dumps(record(page)) for page in PAGES]
    (out / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"documents": len(PAGES)}), encoding="utf-8")
    return out


def asked(monkeypatch, world, decisions, retriever=None, **changes) -> dict:
    built = assembled(monkeypatch, world, model(decisions, repeat=True), retriever)
    return answering.answer(built, question(**changes), RELEVANCE)


@requires_postgres
def test_an_answer_after_a_search_is_a_row_the_scoring_rule_and_the_baseline_read(
    monkeypatch, world
):
    found = OnePage(HOLDER, "Mobile Core costs £16 a month.")
    row = asked(
        monkeypatch, world, [search("mobile core price"), reply("It is £16 a month.")], found
    )
    assert (row["action"], row["right_action"], row["correct"]) == ("answer", True, True)
    assert (row["failure"], row["reply"]) == (None, "It is £16 a month.")
    assert (row["retrieved"], row["retrieved_by_the_first_search"]) == ([HOLDER], [HOLDER])
    assert row["all_needs_retrieved"] is True
    assert row["all_needs_retrieved_by_the_first_search"] is True
    kept = row["searches"]
    assert [(s["query"], s["k"]) for s in kept] == [("mobile core price", 5)]
    assert kept[0]["documents"] == [{"rank": 1, "path": HOLDER, "score": 1.0, "section": 0}]
    assert found.queries == ["mobile core price"]
    # One step of the model to search and one to reply; the wait is to the reply's first
    # word, so the search and the first step are in it.
    assert row["model_calls"] == 2
    assert 0 < row["wait_for_reply_s"] <= row["total_s"]
    assert (row["prompt_tokens"], row["output_tokens"], row["done_reason"]) == (2000, 40, "stop")
    assert json.loads(row["raw"]) == reply("It is £16 a month.")
    assert row["decision"] == "replied_after_search" and row["reply_written_by"] == "model"
    # Every key a baseline row has that the rule, the summary and the comparison read.
    for key in ("id", "type", "split", "wording", "text", "expected", "answer_matches"):
        assert key in row
    assert [step["kind"] for step in row["steps"]] == ["model", "search", "model"]
    # The pages' text is not kept a second time in the row.
    assert "text" not in row["steps"][1]["response"]["documents"][0]


class Slow(OnePage):
    """A search that takes a while to find its page."""

    def search(self, query: str, k: int = 5) -> list[Hit]:
        time.sleep(0.4)
        return super().search(query, k)


@requires_postgres
def test_the_wait_for_the_reply_and_the_first_token_of_a_request_are_two_things(monkeypatch, world):
    decisions = [search("mobile core price"), reply("It is £16 a month.")]
    row = asked(monkeypatch, world, decisions, Slow(HOLDER))
    # The customer waited through the search. The request that wrote the reply was
    # answered at once, and its first token is timed from that request alone.
    assert row["wait_for_reply_s"] >= 0.4 > row["first_token_s"] >= 0
    last = [step for step in row["steps"] if step["kind"] == "model"][-1]["response"]
    assert row["first_token_s"] == last["first_token_ms"] / 1000
    assert row["search_seconds"] >= 0.4 and "search_s" not in row
    # A reply the code wrote has a wait and no request of the model's that wrote it.
    checked = asked(monkeypatch, world, [VERIFY])
    assert checked["reply_written_by"] == "code"
    assert checked["first_token_s"] is None and checked["wait_for_reply_s"] is not None
    # The summary keeps the two apart: the wait under its own name, and under the
    # baseline's names only what is timed as the baseline times it.
    every = answering.summarise_agent([row, checked])["all"]
    assert every["p95_wait_for_reply_s"] > every["median_wait_for_reply_s"] >= 0.2
    assert "p95_search_and_first_token_s" not in every
    assert (every["median_first_token_s"] or 0) < 0.4
    waits = baseline.summarise([row, checked])["all"]
    assert "p95_search_and_first_token_s" not in waits


@requires_postgres
def test_the_pages_of_every_search_are_measured_and_the_first_search_apart(monkeypatch, world):
    pages = ByQuery(
        {
            "core": [Hit(OTHER, "Mobile Lite has 5 GB of data.", 0.4)],
            "mobile core monthly price": [
                Hit(OTHER, "Mobile Lite has 5 GB of data.", 0.6),
                Hit(HOLDER, "Mobile Core costs £16 a month.", 0.5, section=2),
            ],
        }
    )
    decisions = [search("core"), search("mobile core monthly price"), reply("£16 a month.")]
    row = asked(monkeypatch, world, decisions, pages)
    # Each page once, in the order first shown.
    assert row["retrieved"] == [OTHER, HOLDER]
    assert row["retrieved_sections"] == [0, 2]
    assert row["retrieved_by_the_first_search"] == [OTHER]
    assert (row["all_needs_retrieved"], row["any_relevant_retrieved"]) == (True, True)
    assert row["all_needs_retrieved_by_the_first_search"] is False
    assert row["any_relevant_retrieved_by_the_first_search"] is False
    assert [len(s["documents"]) for s in row["searches"]] == [1, 2]
    assert row["searches"][1]["documents"][1] == {
        "rank": 2,
        "path": HOLDER,
        "score": 0.5,
        "section": 2,
    }
    assert (row["model_calls"], row["correct"]) == (3, True)


@requires_postgres
def test_a_question_answered_with_no_search_was_shown_nothing(monkeypatch, world):
    row = asked(monkeypatch, world, [reply("It is £16 a month.")], OnePage(HOLDER))
    assert (row["action"], row["correct"], row["searches"], row["retrieved"]) == (
        "answer",
        True,
        [],
        [],
    )
    assert row["all_needs_retrieved"] is False
    assert row["all_needs_retrieved_by_the_first_search"] is False
    assert (row["search_seconds"], row["model_calls"]) == (0, 1)


@requires_postgres
def test_a_decline_and_a_hand_over_are_the_rule_s_own_actions(monkeypatch, world):
    declined = asked(
        monkeypatch,
        world,
        [{"action": "decline", "text": "I can't help with that here."}],
        expected="decline",
        answer=None,
        needs=[],
        type="out_of_scope",
    )
    assert (declined["action"], declined["correct"]) == ("decline", True)
    handed = asked(
        monkeypatch,
        world,
        [{"action": "hand_off", "team": "complaints team", "text": "A person will take this."}],
        expected="hand_off",
        answer="complaints team",
        needs=[],
        type="hand_off",
    )
    assert (handed["action"], handed["correct"]) == ("hand_off", True)
    assert handed["handed_to"] == "complaints team" and handed["reply_written_by"] == "code"
    # The same hand-over of a question that has an answer is the wrong action, and scored.
    wrong = asked(
        monkeypatch,
        world,
        [{"action": "hand_off", "team": "complaints team", "text": "A person will take this."}],
    )
    assert (wrong["action"], wrong["right_action"], wrong["correct"]) == ("hand_off", False, False)


@requires_postgres
def test_a_turn_that_ended_another_way_keeps_its_name_and_is_never_the_right_action(
    monkeypatch, world
):
    # The agent asked who the customer is: the code's question is the reply.
    checked = asked(monkeypatch, world, [VERIFY])
    assert checked["action"] == "asked_for_identity"
    assert (checked["right_action"], checked["correct"]) == (False, False)
    assert (checked["failure"], checked["reply_written_by"]) == (None, "code")
    # It never stopped searching: the step limit ended the turn, which is a failure.
    stuck = asked(monkeypatch, world, [search("mobile core")], OnePage(HOLDER))
    assert (stuck["action"], stuck["failure"]) == ("gave_up", "gave_up")
    assert (stuck["right_action"], stuck["correct"]) == (False, False)
    assert stuck["model_calls"] == MAX_STEPS
    # The pages it was shown are still measured.
    assert stuck["all_needs_retrieved"] is True
    # Neither is the right action for a question to decline or hand off, either.
    for expected in ("decline", "hand_off"):
        other = asked(
            monkeypatch, world, [VERIFY], expected=expected, answer="complaints team", needs=[]
        )
        assert (other["action"], other["right_action"], other["correct"]) == (
            "asked_for_identity",
            False,
            False,
        )


def options(tmp_path, kb_dir, world, **changes) -> argparse.Namespace:
    plain = {
        "database_url": world,
        "facts": FACTS,
        "kb": kb_dir,
        "rerank": None,
        "questions": tmp_path / "questions.jsonl",
        "subset": None,
        "split": "development",
        "wording": None,
        "out": tmp_path / "run",
        "limit": 0,
        "model": MODEL,
        "base_url": "http://localhost:1",
    }
    return argparse.Namespace(**(plain | changes))


def recorded(monkeypatch) -> None:
    monkeypatch.setattr(provenance, "model_digests", lambda names, url: {MODEL: "digest"})
    monkeypatch.setattr(provenance, "environment", lambda url, models: {"python": "3"})
    monkeypatch.setattr(provenance, "commit", lambda: "abc")


THREE = [
    question(),
    question(id="q-2", key="k-2", text="Can you fix my boiler?", type="out_of_scope",
             expected="decline", answer=None, answer_text=None, needs=[]),
    question(id="q-3", key="k-3", text="How much is Mobile Core?", subsets=[]),
    question(id="q-4", key="k-4", text="How much is it?", split="held_out"),
]  # fmt: skip
SCRIPT = [
    search("mobile core price"),
    reply("It is £16 a month."),
    {"action": "decline", "text": "I can't help with that here."},
    reply("It is £61 a month."),
]


def counts(url: str) -> dict[str, int]:
    """How many rows each table the customer API writes to holds."""
    world = db.Database(url)
    tables = ("sessions", "tool_calls", "pending_actions", "handoffs", "tickets")
    held = {
        table: world.execute(f"select count(*) as rows from {table}").fetchone()["rows"]
        for table in tables
    }
    world.close()
    return held


@requires_postgres
def test_a_run_asks_each_question_of_its_split_once_and_changes_nothing_in_the_database(
    monkeypatch, tmp_path, kb_dir, world
):
    recorded(monkeypatch)
    args = options(tmp_path, kb_dir, world)
    args.questions.write_text("\n".join(json.dumps(q) for q in THREE) + "\n", encoding="utf-8")
    before = counts(world)
    seen: list[dict] = []
    assembled(monkeypatch, world, model(list(SCRIPT), seen), OnePage(HOLDER))
    summary = answering.run(args)
    rows = harness.rows(args.out / "results.jsonl")
    # The held-out question is not asked; each of the others is, in a chat of its own.
    assert [row["id"] for row in rows] == ["q-1", "q-2", "q-3"]
    assert [row["action"] for row in rows] == ["answer", "decline", "answer"]
    assert [row["correct"] for row in rows] == [True, True, False]
    firsts = [body["messages"] for body in seen if "format" in body]
    assert all(sum(1 for m in sent if m["role"] == "user") == 1 for sent in firsts)
    assert counts(world) == before
    every = summary["all"]
    assert (every["questions"], every["correct"], every["failures"]) == (3, 0.6667, 0)
    assert every["actions"] == {"answer": 2, "decline": 1}
    assert (every["searched"], every["searches_a_question"]) == (1, {"0": 2, "1": 1})
    assert every["all_needs_retrieved"] == 0.5
    assert every["all_needs_retrieved_by_the_first_search"] == 0.5
    assert every["answered_and_wrong"] == {"count": 1, "of": 2, "share": 0.5, "answered": 2}
    assert (every["median_model_calls"], every["most_model_calls"]) == (1, 2)
    assert (summary["retriever"], summary["prompt"], summary["model"]) == (
        "keyword",
        answering.PROMPT,
        MODEL,
    )
    assert set(summary["read_with"]) == set(answering.READ_WITH)
    assert summary["kind_of_run"] == "agent" and "wait_for_reply_s" in summary["read_with"]["wait"]
    assert every["median_wait_for_reply_s"] is not None
    assert "p95_search_and_first_token_s" not in every
    made = json.loads((args.out / "run.json").read_text())
    assert made["inputs"]["questions"] == provenance.file_hash(args.questions)
    assert {"kb", "kb_content", "facts"} <= set(made["inputs"])
    settings = made["settings"]
    assert (settings["split"], settings["subset"], settings["limit"]) == ("development", None, 0)
    assert settings["limit_leaves_out"] is None
    assert settings["database"] == db.database_name(world) and "run_database" not in settings
    hashes = assembly.agent_hashes(assembly.assemble(world, FACTS, MODEL, "x").assistant)
    assert settings == settings | hashes
    assert settings["kb_documents"] == {"documents": 2} | {
        "sha256": assembly.documents_hash(world)["sha256"]
    }


@requires_postgres
def test_a_run_cut_off_goes_on_after_its_last_row_and_stops_if_what_made_it_changed(
    monkeypatch, tmp_path, kb_dir, world
):
    recorded(monkeypatch)
    args = options(tmp_path, kb_dir, world)
    args.questions.write_text("\n".join(json.dumps(q) for q in THREE) + "\n", encoding="utf-8")
    assembled(monkeypatch, world, model(list(SCRIPT)), OnePage(HOLDER))
    answering.run(args)
    results = args.out / "results.jsonl"
    whole = results.read_text(encoding="utf-8").splitlines()
    results.write_text("\n".join(whole[:2]) + "\n", encoding="utf-8")
    # Only the question with no row is asked again.
    seen: list[dict] = []
    assembled(monkeypatch, world, model([reply("It is £16 a month.")], seen), OnePage(HOLDER))
    summary = answering.run(args)
    rows = harness.rows(results)
    assert [row["id"] for row in rows] == ["q-1", "q-2", "q-3"]
    assert len([body for body in seen if "format" in body]) == 1
    assert (rows[2]["correct"], summary["all"]["correct"]) == (True, 1.0)
    # Other questions, another limit or other instructions are not the run that was started.
    assembled(monkeypatch, world, model([]), OnePage(HOLDER))
    with pytest.raises(SystemExit, match=r"something different: settings\.limit"):
        answering.run(options(tmp_path, kb_dir, world, limit=1))
    args.questions.write_text(json.dumps(question(text="Another?")) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"something different: inputs\.questions"):
        answering.run(args)
    args.questions.write_text("\n".join(json.dumps(q) for q in THREE) + "\n", encoding="utf-8")
    built = assembly.assemble

    def reworded(*given, **named):
        made = built(*given, **named)
        made.assistant.system += "\nBe brief."
        return made

    monkeypatch.setattr(answering, "assemble", reworded)
    with pytest.raises(SystemExit, match=r"settings\.system_prompt_sha256"):
        answering.run(args)


@requires_postgres
def test_a_trial_asks_only_the_first_questions_and_a_subset_only_its_own(
    monkeypatch, tmp_path, kb_dir, world
):
    recorded(monkeypatch)
    args = options(tmp_path, kb_dir, world, limit=1)
    args.questions.write_text("\n".join(json.dumps(q) for q in THREE) + "\n", encoding="utf-8")
    assembled(monkeypatch, world, model(list(SCRIPT)), OnePage(HOLDER))
    summary = answering.run(args)
    assert summary["all"]["questions"] == 1
    assert "A trial: the first 1 questions" in summary["read_with"]["trial"]
    smoke = options(tmp_path, kb_dir, world, subset="smoke", out=tmp_path / "smoke")
    assembled(monkeypatch, world, model(list(SCRIPT)), OnePage(HOLDER))
    answering.run(smoke)
    assert [row["id"] for row in harness.rows(smoke.out / "results.jsonl")] == ["q-1", "q-2"]


@requires_postgres
def test_a_trial_writes_no_blind_labelled_question_into_a_run_folder_unasked(
    monkeypatch, tmp_path, kb_dir, world
):
    recorded(monkeypatch)
    blind_first = [question(subsets=["smoke", "gold", "gold_blind"]), *THREE[1:]]
    lines = "\n".join(json.dumps(q) for q in blind_first) + "\n"

    def run(**changes) -> tuple[list[str], dict, dict]:
        args = options(tmp_path, kb_dir, world, **changes)
        args.questions.write_text(lines, encoding="utf-8")
        assembled(monkeypatch, world, model([reply("It is £16 a month.")], repeat=True))
        summary = answering.run(args)
        ids = [row["id"] for row in harness.rows(args.out / "results.jsonl")]
        return ids, summary, json.loads((args.out / "run.json").read_text())["settings"]

    # The first question is blind-labelled: a trial of one starts at the next.
    ids, summary, settings = run(limit=1, out=tmp_path / "trial")
    assert ids == ["q-2"]
    assert (settings["limit"], settings["limit_leaves_out"]) == (1, "gold_blind")
    assert "not blind-labelled (gold_blind)" in summary["read_with"]["trial"]
    ids, _, _ = run(limit=2, out=tmp_path / "trial-of-two")
    assert ids == ["q-2", "q-3"]
    # Asked for by name, the blind-labelled questions are what a trial takes.
    ids, summary, settings = run(limit=1, subset="gold_blind", out=tmp_path / "asked")
    assert ids == ["q-1"] and settings["limit_leaves_out"] is None
    assert "of the subset asked for" in summary["read_with"]["trial"]
    # A run with no limit asks every question of its split, blind-labelled or not.
    ids, summary, settings = run(out=tmp_path / "whole")
    assert ids == ["q-1", "q-2", "q-3"] and "trial" not in summary["read_with"]


@requires_postgres
def test_a_reworded_question_is_asked_as_reworded(monkeypatch, tmp_path, kb_dir, world):
    recorded(monkeypatch)
    wording = tmp_path / "reworded.jsonl"
    wording.write_text(json.dumps({"id": "q-1", "text": "What's Mobile Core a month?"}) + "\n")
    args = options(tmp_path, kb_dir, world, wording=[wording], limit=1)
    args.questions.write_text("\n".join(json.dumps(q) for q in THREE) + "\n", encoding="utf-8")
    seen: list[dict] = []
    assembled(monkeypatch, world, model(list(SCRIPT), seen), OnePage(HOLDER))
    answering.run(args)
    row = harness.rows(args.out / "results.jsonl")[0]
    assert (row["wording"], row["text"]) == ("reworded", "What's Mobile Core a month?")
    assert seen[0]["messages"][-1]["content"].endswith("What's Mobile Core a month?")
    made = json.loads((args.out / "run.json").read_text())
    assert made["inputs"]["wording"] == provenance.file_hash(wording)


@requires_postgres
def test_a_folder_of_other_documents_than_the_database_holds_stops_the_run(
    monkeypatch, tmp_path, kb_dir, world
):
    recorded(monkeypatch)
    args = options(tmp_path, kb_dir, world)
    args.questions.write_text(json.dumps(question()) + "\n", encoding="utf-8")
    changed = record(PAGES[0]) | {"sha256": "0" * 64}
    lines = [json.dumps(changed), json.dumps(record(PAGES[1]))]
    (kb_dir / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assembled(monkeypatch, world, model([]), NoPages())
    with pytest.raises(SystemExit, match="are not the ones the database holds"):
        answering.run(args)
    assert not args.out.exists()


def script(name: str):
    path = Path(__file__).parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def says(text: str):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        chunks = [
            {"message": {"role": "assistant", "content": text}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 900, "eval_count": 20},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return httpx.MockTransport(handler)


@requires_postgres
def test_a_run_pairs_with_a_baseline_run_and_is_scored_again_and_reported_by_the_same_commands(
    monkeypatch, tmp_path, kb_dir, world
):
    recorded(monkeypatch)
    args = options(tmp_path, kb_dir, world)
    args.questions.write_text("\n".join(json.dumps(q) for q in THREE) + "\n", encoding="utf-8")
    assembled(monkeypatch, world, model(list(SCRIPT)), OnePage(HOLDER))
    summary = answering.run(args)
    # A baseline run of the same questions: one request a question, every reply £16.
    from chihozhwagroup.ollama import OllamaClient

    said = json.dumps({"action": "answer", "reply": "It is £16 a month."})
    client = OllamaClient("subject", num_ctx=8192, transport=says(said))
    monkeypatch.setattr(baseline, "OllamaClient", lambda *a, **k: client)
    monkeypatch.setattr(baseline, "make_retriever", lambda *a, **k: OnePage(HOLDER))
    monkeypatch.setattr(provenance, "model_digests", lambda names, url: dict.fromkeys(names, "d"))
    before = argparse.Namespace(
        questions=args.questions, subset=None, wording=None, split="development", limit=0,
        model="subject", retriever="keyword", base_url="http://localhost:1", prompt="baseline",
        top_k=5, thinking=False, rerank=None, rerank_depth=None, sections=False, kb=kb_dir,
        out=tmp_path / "baseline",
    )  # fmt: skip
    baseline.run(before)
    compare = script("compare_runs")
    a, b = compare.load(before.out), compare.load(args.out)
    assert sorted(a) == sorted(b) == ["q-1", "q-2", "q-3"]
    records = {"a": compare.produced_by(before.out), "b": compare.produced_by(args.out)}
    keys = compare.answer_keys(records, args.questions, one_key=False)
    assert (keys["question_files_differ"], keys["scored_at_commit"]) == (False, "abc")
    result = compare.compare(a, b, compare.question_keys(args.questions))
    assert (result["questions"], result["right_in_a_only"], result["right_in_b_only"]) == (3, 1, 1)
    kinds = compare.by_what_was_expected(a, b, compare.question_keys(args.questions))
    assert set(kinds) == {"answer", "decline"}
    # Scored again by the rule, the rows and the summary are what they were.
    rows = (args.out / "results.jsonl").read_text(encoding="utf-8")
    again = answering.rescore(args)
    assert (args.out / "results.jsonl").read_text(encoding="utf-8") == rows
    assert {k: v for k, v in again.items() if k != "produced_by"} == {
        k: v for k, v in summary.items() if k != "produced_by"
    }
    assert again["produced_by"]["rescored_at"] == ["abc"]
    args.questions.write_text(json.dumps(question(answer=1700)) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not the questions file this run was made from"):
        answering.rescore(args)
    # The report gives the run a row with a cell for every heading, and its notes.
    report = script("build_report")
    text = report.answering({"baseline": json.loads((before.out / "summary.json").read_text()),
                             "agent": again})  # fmt: skip
    cells = [line.count("|") for line in text.splitlines() if line.startswith("|")]
    assert len(set(cells)) == 1 and len(cells) == 4
    assert f"| agent | {answering.PROMPT} | keyword search | 3 | 66.7% |" in text
    assert "`agent` is a run of the support app's agent." in text
    assert "- How the turns ended: answer 2, decline 1." in text
    assert "- Searched for 1 of 3 questions" in text
    assert "- Not a first look: " in text
    assert "`baseline` is a run" not in text
    # The times of the two kinds of run are shown for what each is.
    before_summary = json.loads((before.out / "summary.json").read_text())
    before_summary["all"] |= {"median_first_token_s": 2.7, "p95_first_token_s": 4.3}
    before_summary["all"] |= {"p95_search_and_first_token_s": 5.1}
    timed = json.loads(json.dumps(again))
    timed["all"] |= {"median_first_token_s": 0.4, "p95_first_token_s": 0.9}
    timed["all"] |= {"median_wait_for_reply_s": 6.2, "p95_wait_for_reply_s": 9.8}
    text = report.answering({"baseline": before_summary, "agent": timed})
    table = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith("|")
    ]
    header = table[0]
    by_run = {line[0]: dict(zip(header, line, strict=True)) for line in table[2:]}
    times = ["First token, median", "First token, 95th percentile"]
    times += [
        "Search and first token, 95th percentile",
        "First token of the reply, 95th percentile",
    ]
    assert [by_run["baseline"][name] for name in times] == ["2.7 s", "4.3 s", "5.1 s", "4.3 s"]
    # The agent's wait is in the one column that has the search in it, and nowhere else.
    assert [by_run["agent"][name] for name in times] == ["0.4 s", "0.9 s", "9.8 s", "n/a"]
    assert "9.8 s" not in [by_run["agent"][name] for name in times[:2]]
    assert "A run of the support app's agent makes several chat requests" in text
    assert "given under Search and first token, and in no other column" in text
    assert "- Wait: " in text and "- First token: " not in text
    # A report of baseline runs alone says nothing of the agent's times.
    alone = report.answering({"baseline": before_summary})
    assert "several chat requests" not in alone
    # The gate compares the wait only between two runs of one kind.
    gate = script("check_gate")
    assert gate.kind_of(before_summary) == "the one-request baseline"
    assert gate.kind_of(timed) == "the support app's agent"
    why = gate.timing_not_compared(before_summary, timed)
    assert "the reference is a run of the one-request baseline" in why
    assert "the run is a run of the support app's agent" in why
    assert "median_first_token_s" in why and "median_wait_for_reply_s" in why
    # The agent's 0.4 s is not held against the baseline's 2.7 s, nor its 6.2 s wait.
    slower = json.loads(json.dumps(timed))
    slower["all"] |= {"median_first_token_s": 99.0, "median_wait_for_reply_s": 99.0}
    assert not [
        line for line in gate.failures(before_summary, slower, 100, 0.25) if "median" in line
    ]
    # Correctness and failures are compared all the same.
    worse = json.loads(json.dumps(timed))
    worse["all"] |= {"correct": before_summary["all"]["correct"] - 0.2}
    worse["all"] |= {"failures": before_summary["all"]["failures"] + 1}
    found = gate.failures(before_summary, worse, 3.0, 0.25)
    assert [line.split(":")[0] for line in found] == ["correct", "failures"]
    # Two runs of the agent are compared by the wait, and two of the baseline as before.
    assert gate.timing_not_compared(timed, slower) is None
    assert gate.failures(timed, slower, 3.0, 0.25) == [
        "median_wait_for_reply_s: 99.0 against 6.2 (allowed 25% slower)"
    ]
    assert gate.failures(timed, timed, 3.0, 0.25) == []
    late = json.loads(json.dumps(before_summary))
    late["all"] |= {"median_first_token_s": 3.5}
    assert gate.timing_not_compared(before_summary, late) is None
    assert gate.failures(before_summary, late, 3.0, 0.25) == [
        "median_first_token_s: 3.5 against 2.7 (allowed 25% slower)"
    ]
