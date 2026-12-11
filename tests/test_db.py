"""The database layer: the migrations match the tables the code declares, scratch and run
databases are made and dropped by name, and one SQL wrapper reads SQLite and PostgreSQL alike."""

import sqlite3
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from pg import empty_database, requires_postgres, server_url

from chihozhwagroup import db


def own(name, kind, parent):
    return name in db.SCHEMAS if kind == "schema" else True


@pytest.fixture
def empty():
    url = empty_database()
    yield url
    db.drop_database(url)


def schema_of(change) -> str | None:
    """The schema a difference found by Alembic is in."""
    if isinstance(change, list):  # a change to a column comes as a list of one
        change = change[0]
    if change[0] in ("add_table", "remove_table"):
        return change[1].schema
    if change[0] in ("add_index", "remove_index"):
        return change[1].table.schema
    if change[0].startswith("modify_"):
        return change[1]
    item = change[1]
    return getattr(getattr(item, "table", None), "schema", None)


@requires_postgres
def test_the_first_migration_makes_exactly_the_declared_world_and_kb(empty):
    db.migrate(empty, "0001_world_kb")
    # A plain search path, so that no schema of ours is read as the default one.
    engine = sa.create_engine(empty, poolclass=sa.NullPool)
    try:
        with engine.connect() as connection:
            context = MigrationContext.configure(
                connection,
                opts={"include_schemas": True, "include_name": own, "compare_type": True},
            )
            # The app's tables, declared by another module, are a later migration's.
            changes = [
                change
                for change in compare_metadata(context, db.metadata)
                if schema_of(change) in db.SCHEMAS
            ]
            schemas = set(sa.inspect(connection).get_schema_names())
    finally:
        engine.dispose()
    assert changes == []
    assert {"world", "kb"} <= schemas


@requires_postgres
def test_the_migrations_go_down_and_up_again(empty):
    db.migrate(empty)
    from alembic import command

    config = db.alembic_config(empty)
    command.downgrade(config, "base")
    world = db.Database(empty)
    left = world.execute(
        "select count(*) as n from information_schema.tables where table_schema in ('world', 'kb')"
    ).fetchone()
    world.close()
    assert left["n"] == 0
    db.migrate(empty)
    world = db.Database(empty)
    assert world.execute("select count(*) as n from world.customers").fetchone()["n"] == 0
    world.close()


@requires_postgres
def test_only_scratch_and_run_databases_can_be_dropped():
    url = server_url()
    assert url is not None
    for name in ("chihozhwa", "chihozhwa_test", "postgres", "zrp_anything"):
        with pytest.raises(ValueError):
            db.drop_database(db.with_database(url, name))
    with pytest.raises(ValueError):
        db.create_database(url, "Bad-Name; drop")


@requires_postgres
def test_a_clone_holds_the_rows_and_is_its_own(empty):
    db.migrate(empty)
    source = db.Database(empty)
    source.execute(
        "insert into customers (customer_id, full_name, date_of_birth, email, town_id, "
        "billing_postcode, joined_on, bill_day, pays_by, paper_bill, vulnerable, "
        "marketing_opt_in) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "C000001",
            "Ada Example",
            "1980-01-02",
            "a@example.com",
            "leeds",
            "LS1 1AA",
            "2025-01-01",
            1,
            "direct_debit",
            False,
            False,
            False,
        ),
    )
    source.close()
    copy = db.clone_database(empty, db.scratch_name())
    try:
        assert db.database_name(copy).startswith(db.TEST_PREFIX)
        cloned = db.Database(copy)
        assert cloned.execute("select full_name from customers").fetchone()[0] == "Ada Example"
        cloned.execute("delete from customers")
        cloned.close()
        again = db.Database(empty)
        assert again.execute("select count(*) as n from customers").fetchone()["n"] == 1
        again.close()
    finally:
        db.drop_database(copy)
    assert not db.database_exists(empty, db.database_name(copy))


@requires_postgres
def test_a_run_database_is_named_for_the_run_and_replaced_only_when_asked(empty):
    db.migrate(empty)
    url = db.run_database("unit test 1", source_url=empty)
    try:
        assert db.database_name(url) == db.RUN_PREFIX + "unit_test_1"
        with pytest.raises(SystemExit):
            db.run_database("unit test 1", source_url=empty)
        assert db.run_database("unit test 1", source_url=empty, replace=True) == url
    finally:
        db.drop_database(url)


def databases(tmp_path):
    """The wrapper over a SQLite file, and over PostgreSQL when a test database is set."""
    file = tmp_path / "t.sqlite"
    sqlite3.connect(file).executescript(
        "create table things (id text primary key, n integer, flag integer, note text)"
    )
    yield db.Database(file)
    if server_url() is None:
        return
    url = empty_database()
    try:
        made = db.Database(url)
        made.execute(
            "create table public.things (id text primary key, n integer, flag boolean, note text)"
        )
        yield made
    finally:
        db.drop_database(url)


def test_the_wrapper_reads_and_writes_alike_on_both(tmp_path):
    for world in databases(tmp_path):
        world.execute("insert into things values (?, ?, ?, ?)", ("a", 1, True, "50% off"))
        world.execute("insert into things values (?, ?, ?, ?)", ("b", 2, False, None))
        row = world.execute("select * from things where note like '50%' and n = ?", (1,)).fetchone()
        assert row["id"] == row[0] == "a" and bool(row["flag"])
        assert (
            world.execute(
                "select id from things where note is not distinct from ?", (None,)
            ).fetchone()["id"]
            == "b"
        )
        with pytest.raises(RuntimeError), world.transaction():
            world.execute("delete from things")
            raise RuntimeError
        assert len(world.execute("select * from things").fetchall()) == 2
        with world.transaction():
            world.execute("delete from things where id = ?", ("b",))
        assert [r["id"] for r in world.execute("select id from things")] == ["a"]
        world.close()


def test_a_sqlite_file_is_still_a_database(tmp_path):
    world = db.Database(Path(tmp_path / "new.sqlite"))
    assert not world.postgres and world.rowid == "rowid"
    world.close()
