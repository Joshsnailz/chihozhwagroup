"""PostgreSQL for the tests: scratch databases on the test server, made and dropped here.

Every database a test makes is called `chihozhwa_t_` and a random part, is made through
the test database (`CHIHOZHWA_TEST_DATABASE_URL`), and is dropped when the test is done.
With no test database set, or none reachable, the tests that need one are skipped.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import pytest
import sqlalchemy as sa

from chihozhwagroup import db
from chihozhwagroup.config import Settings

FACTS = Path(__file__).parent.parent / "facts"


class Url(str):
    """A database URL that shows itself without its password, so that a failing test, which
    prints the values its fixtures gave it, does not print one."""

    def __repr__(self) -> str:
        return repr(sa.make_url(str(self)).render_as_string(hide_password=True))


@cache
def server_url() -> str | None:
    """The test database's URL when it is set and answers, else None."""
    url = Settings().test_database_url
    if not url:
        return None
    engine = sa.create_engine(url, poolclass=sa.NullPool)
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("select 1")
    except sa.exc.OperationalError:
        return None
    finally:
        engine.dispose()
    return url


def why_skipped() -> str:
    return "No PostgreSQL test database: set CHIHOZHWA_TEST_DATABASE_URL to one that answers."


requires_postgres = pytest.mark.skipif(server_url() is None, reason=why_skipped())


def skip_without_server() -> None:
    """Skip the test asking, or every test of the fixture asking, when no test database
    answers. For a module where only some tests need one."""
    if server_url() is None:
        pytest.skip(why_skipped())


def empty_database() -> str:
    """A new, empty scratch database, and its URL."""
    url = server_url()
    assert url is not None, why_skipped()
    return Url(db.create_database(url, db.scratch_name()))


def seeded_world(customers: int, seed: int, with_kb: bool = False) -> str:
    """A scratch database migrated and filled as `chihozhwagroup.seed` fills one."""
    from chihozhwagroup.seed import seed as fill

    url = empty_database()
    try:
        fill(url, FACTS, customers=customers, world_seed=seed, with_kb=with_kb)
    except BaseException:
        db.drop_database(url)
        raise
    return url


@contextmanager
def scratch(url: str) -> Iterator[str]:
    """A copy of a seeded scratch database for one test, dropped after it."""
    copy = Url(db.clone_database(url, db.scratch_name()))
    try:
        yield copy
    finally:
        db.drop_database(copy)
