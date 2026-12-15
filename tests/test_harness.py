"""What the evaluation runs share: the run's own database and the world it started on."""

import json
import uuid
from pathlib import Path

import pytest
from pg import FACTS, requires_postgres, scratch, seeded_world

from chihozhwagroup import db, harness

pytestmark = requires_postgres


@pytest.fixture(scope="module")
def template():
    url = seeded_world(customers=60, seed=3)
    yield url
    db.drop_database(url)


@pytest.fixture
def folder(template, tmp_path):
    """A run folder of a name of its own, whose database is dropped after the test."""
    out = tmp_path / f"run-{uuid.uuid4().hex[:10]}"
    yield out
    left = db.with_database(template, harness.run_database_name("tasks", out))
    if db.database_exists(db.with_database(template, "postgres"), db.database_name(left)):
        db.drop_database(left)


def named_in(out: Path) -> dict:
    return json.loads((out / harness.DATABASE_FILE).read_text())


def test_the_folder_names_the_run_database_before_it_is_cloned(template, folder, monkeypatch):
    clone = db.run_database
    seen: list[dict] = []

    def watched(run: str, source_url: str | None = None, replace: bool = False) -> str:
        seen.append(named_in(folder))
        return clone(run, source_url=source_url, replace=replace)

    monkeypatch.setattr(db, "run_database", watched)
    url, cloned_from, resumed = harness.run_database(folder, "tasks", template)
    name = harness.run_database_name("tasks", folder)
    # The name written first is the one the clone was given.
    assert seen == [{"run_database": name, "cloned_from": db.database_name(template)}]
    assert (db.database_name(url), cloned_from, resumed) == (
        name,
        db.database_name(template),
        False,
    )
    assert named_in(folder)["run_database"] == name
    # The same folder gets the same database back, as a run being resumed.
    assert harness.run_database(folder, "tasks", template) == (url, cloned_from, True)
    assert len(seen) == 1


def test_a_clone_that_fails_leaves_no_name_in_the_folder(template, folder, monkeypatch):
    def refused(*given, **named):
        raise RuntimeError("source database is being accessed by other users")

    monkeypatch.setattr(db, "run_database", refused)
    with pytest.raises(SystemExit, match="could not be cloned .* stop the app's server first"):
        harness.run_database(folder, "tasks", template)
    assert not (folder / harness.DATABASE_FILE).exists()

    def stopped(*given, **named):
        raise SystemExit("The run name is too long to name a database by.")

    monkeypatch.setattr(db, "run_database", stopped)
    with pytest.raises(SystemExit, match="too long"):
        harness.run_database(folder, "tasks", template)
    assert not (folder / harness.DATABASE_FILE).exists()


def test_a_database_left_by_another_folder_stops_the_run_and_the_message_says_what_to_do(
    template, folder
):
    url, _, _ = harness.run_database(folder, "tasks", template)
    name = db.database_name(url)
    # The folder is gone and its database is not: a kept database, or a removed folder.
    (folder / harness.DATABASE_FILE).unlink()
    with pytest.raises(SystemExit) as stop:
        harness.run_database(folder, "tasks", template)
    message = str(stop.value)
    assert f"The run database {name} exists already" in message
    assert "another folder name" in message and f"dropdb {name}" in message
    # Nothing was written for a run that did not start.
    assert not (folder / harness.DATABASE_FILE).exists()


def test_a_start_cut_off_before_the_clone_was_made_is_not_a_run_to_resume(template, folder):
    name = harness.run_database_name("tasks", folder)
    folder.mkdir()
    cut_off = {"run_database": name, "cloned_from": db.database_name(template)}
    (folder / harness.DATABASE_FILE).write_text(json.dumps(cut_off))
    # The folder names a database that was never made, and holds no row: it is cloned now.
    url, _, resumed = harness.run_database(folder, "tasks", template)
    assert (db.database_name(url), resumed) == (name, False)
    # With a finished row the database was this run's, and without it the run cannot go on.
    db.drop_database(url)
    (folder / "results.jsonl").write_text(json.dumps({"id": "t-1"}) + "\n")
    with pytest.raises(SystemExit, match="which is gone, so the run cannot be resumed"):
        harness.run_database(folder, "tasks", template)


def test_two_clones_of_one_database_have_one_fingerprint_and_a_change_gives_another(template):
    whole = harness.world_fingerprint(template, FACTS)
    assert (whole["as_freshly_seeded"], whole["rows_written_by_the_api"]) == (True, 0)
    assert whole["build"]["seed"] == 3 and whole["build"]["customers"] == 60
    assert whole["rows"]["customers"] == 60 and whole["rows"]["sessions"] == 0
    assert set(whole["rows"]) == {table.name for table in harness.WORLD_TABLES}
    with scratch(template) as one, scratch(template) as two:
        assert (
            harness.world_fingerprint(one, FACTS) == harness.world_fingerprint(two, FACTS) == whole
        )
        world = db.Database(two)
        line = world.execute("select line_id from mobile_lines order by line_id").fetchone()[0]
        world.execute(
            "update mobile_lines set roaming_enabled = not roaming_enabled where line_id = ?",
            (line,),
        )
        world.close()
        changed = harness.world_fingerprint(two, FACTS)
        # A world used by hand: one line differs from what the seed generates.
        assert changed["sha256"] != whole["sha256"] and changed["as_freshly_seeded"] is False
        assert (changed["rows"], changed["build"]) == (whole["rows"], whole["build"])
        # What the API writes is part of the world too.
        world = db.Database(one)
        customer = world.execute("select customer_id from customers").fetchone()[0]
        world.execute(
            "insert into sessions (token, customer_id, verified, failed_attempts) "
            "values ('tok-x', ?, false, 1)",
            (customer,),
        )
        world.close()
        used = harness.world_fingerprint(one, FACTS)
        assert used["sha256"] != whole["sha256"] and used["as_freshly_seeded"] is False
        assert used["rows_written_by_the_api"] == 1


def test_whether_the_world_is_a_fresh_seed_is_not_claimed_where_it_cannot_be_told(
    template, tmp_path
):
    # Other facts than the world was seeded from: the seed cannot be generated again
    # from them, so the build's own hash is all there is to compare.
    other = tmp_path / "facts"
    other.mkdir()
    for file in FACTS.glob("*.yaml"):
        (other / file.name).write_bytes(file.read_bytes())
    (other / "extra.yaml").write_text("{}\n")
    found = harness.world_fingerprint(template, other)
    assert found["as_freshly_seeded"] is None
    assert len(found["build"]["content_sha256"]) == 64
    assert found["sha256"] == harness.world_fingerprint(template, FACTS)["sha256"]
    with scratch(template) as url:
        world = db.Database(url)
        world.execute("delete from build")
        world.close()
        unbuilt = harness.world_fingerprint(url, FACTS)
        assert (unbuilt["build"], unbuilt["as_freshly_seeded"]) == (None, None)
        assert unbuilt["sha256"] == found["sha256"]


def test_the_world_at_the_start_is_measured_once_and_kept(template, folder):
    url, _, _ = harness.run_database(folder, "tasks", template)
    first = harness.world_at_the_start(folder, url, FACTS, rows_already=0)
    assert first == harness.world_fingerprint(template, FACTS)
    assert named_in(folder)[harness.WORLD] == first
    # Rows played since have changed the database; the world kept is the one at the start.
    world = db.Database(url)
    world.execute("update mobile_lines set roaming_enabled = not roaming_enabled")
    world.close()
    assert harness.world_fingerprint(url, FACTS)["sha256"] != first["sha256"]
    assert harness.world_at_the_start(folder, url, FACTS, rows_already=3) == first
    # A folder with rows and no world kept cannot have it measured afterwards.
    named = named_in(folder)
    del named[harness.WORLD]
    (folder / harness.DATABASE_FILE).write_text(json.dumps(named))
    with pytest.raises(SystemExit, match="cannot be measured now"):
        harness.world_at_the_start(folder, url, FACTS, rows_already=3)
    assert harness.WORLD not in named_in(folder)


def test_the_steps_the_code_makes_are_told_from_the_models_calls():
    asked = {"kind": "tool", "request": {"tool": "get_bills", "arguments": {}}}
    looked_up = {"kind": "tool", "request": {"tool": "get_account", "arguments": {}, "by": "code"}}
    decided = {
        "kind": "tool",
        "request": {"confirmation_id": "C1", "approve": True, "route": "confirmation"},
    }
    assert [harness.made_by_code(step) for step in (asked, looked_up, decided)] == [
        False,
        True,
        True,
    ]
    steps = [
        {"kind": "identity", "status": "asked"},
        {"kind": "identity", "status": "failed"},
        {"kind": "tool", "status": "failed"},
        {"kind": "identity", "status": "verified"},
    ]
    assert harness.failed_identity_checks(steps) == 1
