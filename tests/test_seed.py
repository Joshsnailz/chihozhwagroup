"""Seeding PostgreSQL gives the same world as the SQLite build, and the same knowledge base
as the files, and doing it again gives the same again."""

import json
import sqlite3

import pytest
from pg import FACTS, empty_database, requires_postgres

from chihozhwagroup import db, kb, mockdata
from chihozhwagroup.retrieval import KeywordIndex, documents_from_database, shown_text
from chihozhwagroup.seed import seed

pytestmark = requires_postgres

CUSTOMERS, SEED = 300, 11


@pytest.fixture(scope="module")
def seeded():
    url = empty_database()
    try:
        first = seed(url, FACTS, customers=CUSTOMERS, world_seed=SEED)
        yield url, first
    finally:
        db.drop_database(url)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("seed")
    mockdata.build(FACTS, out / "mock", customers=CUSTOMERS, seed=SEED)
    kb.build(FACTS, out / "kb")
    return out


def plain(value):
    """A value as the SQLite file holds it."""
    if isinstance(value, bool):
        return int(value)
    return value


def table_rows(world, table, sqlite_columns):
    order = ", ".join(column.name for column in table.primary_key.columns)
    names = ", ".join(sqlite_columns)
    return [
        tuple(plain(value) for value in row.values())
        for row in world.execute(f"select {names} from {table.name} order by {order}")
    ]


def test_the_world_is_row_for_row_the_sqlite_build(seeded, built):
    url, _ = seeded
    file = sqlite3.connect(built / "mock" / "customers.sqlite")
    world = db.Database(url)
    try:
        for table in db.GENERATED:
            columns = [row[1] for row in file.execute(f"pragma table_info({table.name})")]
            order = ", ".join(column.name for column in table.primary_key.columns)
            expected = file.execute(
                f"select {', '.join(columns)} from {table.name} order by {order}"
            ).fetchall()
            assert table_rows(world, table, columns) == expected, table.name
            assert expected, f"{table.name} is empty"
    finally:
        world.close()
        file.close()


def test_the_build_record_says_what_was_built(seeded, built):
    url, first = seeded
    record = json.loads((built / "mock" / "manifest.json").read_text())
    world = db.Database(url)
    row = world.execute("select * from world.build").fetchone()
    world.close()
    assert row["seed"] == SEED and row["rows"] == first["world"]["rows"]
    assert row["facts_sha256"] == record["facts_sha256"]
    assert row["content_sha256"] == record["content_sha256"]


def test_the_knowledge_base_is_the_files(seeded, built):
    url, _ = seeded
    manifest = [
        json.loads(line)
        for line in (built / "kb" / "manifest.jsonl").read_text().splitlines()
        if line
    ]
    world = db.Database(url)
    try:
        documents = {
            row["path"]: row for row in world.execute("select * from kb.documents").fetchall()
        }
        assert len(documents) == len(manifest)
        for record in manifest:
            row = documents[record["path"]]
            assert row["sha256"] == record["sha256"]
            assert bytes(row["body"]) == (built / "kb" / record["path"]).read_bytes()
        statements = world.execute("select count(*) as n from kb.statements").fetchone()["n"]
        assert statements == sum(len(record["states"]) for record in manifest)
        stale = world.execute(
            "select count(*) as n from kb.manifest where status = 'stale'"
        ).fetchone()["n"]
        assert stale == sum(record["status"] == "stale" for record in manifest)
    finally:
        world.close()


def test_search_over_the_table_ranks_as_over_the_files(seeded, built):
    url, _ = seeded
    from_files = KeywordIndex(built / "kb")
    from_table = KeywordIndex(None, documents=documents_from_database(url))
    assert from_table.paths == from_files.paths
    assert from_table.texts == from_files.texts
    for question in (
        "How much is roaming in Spain?",
        "Can I get full fibre in Leeds?",
        "What happens if I lose my phone?",
        "price of a call to Pakistan",
    ):
        assert from_table.search(question, 10) == from_files.search(question, 10)
    hit = from_table.search("lost phone", 1)[0]
    assert shown_text(from_table, hit.path) == shown_text(built / "kb", hit.path)


def test_seeding_again_gives_the_same_and_does_not_add(seeded):
    url, first = seeded
    world = db.Database(url)
    world.execute(
        "insert into sessions (token, customer_id, verified, failed_attempts) values (?, ?, ?, ?)",
        ("t-left-over", "C000001", True, 0),
    )
    world.close()
    again = seed(url, FACTS, customers=CUSTOMERS, world_seed=SEED)
    assert again == first
    world = db.Database(url)
    try:
        assert world.execute("select count(*) as n from sessions").fetchone()["n"] == 0
        assert world.execute("select count(*) as n from customers").fetchone()["n"] == CUSTOMERS
    finally:
        world.close()


def test_a_table_pointing_at_the_world_stops_the_seed_unless_cascade_is_given():
    url = empty_database()
    try:
        seed(url, FACTS, customers=20, world_seed=SEED, with_kb=False)
        world = db.Database(url)
        world.execute("create table public.notes (customer_id text references world.customers)")
        world.execute("insert into public.notes values (?)", ("C000001",))
        world.close()
        with pytest.raises(SystemExit, match="--cascade"):
            seed(url, FACTS, customers=20, world_seed=SEED, with_kb=False)
        seed(url, FACTS, customers=20, world_seed=SEED, with_kb=False, cascade=True)
        world = db.Database(url)
        assert world.execute("select count(*) as n from public.notes").fetchone()["n"] == 0
        world.close()
    finally:
        db.drop_database(url)
