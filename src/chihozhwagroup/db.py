"""The PostgreSQL schemas of the mock world and the knowledge base, and how to reach them.

One database holds three schemas. This module defines two of them:

- `world`: the mock telecom that `mockdata` generates (customers, lines, bills, outages,
  tickets) and the state the mock customer API writes as tools are called (sessions,
  pending changes, hand-offs, orders, the log of every call).
- `kb`: the knowledge-base documents that `kb` generates, apart from their answer key.
  `kb.documents` holds what a reader sees (path and text) and is all that search reads.
  `kb.manifest`, `kb.statements` and `kb.mentions` hold which facts each document states
  and whether it is out of date, which is the answer key and is never searched.

The `app` schema (admins, conversations, the audit of each turn) is defined elsewhere and
joins the same migrations. Alembic owns every table; `migrate` runs it to the head.

Times in `world` are the mock world's own clock (the facts' "as of" day at noon), with no
time zone, as `mockdata` writes them.

`Database` is one way to run SQL against either the world in PostgreSQL or a world in a
SQLite file as `mockdata` builds it, with `?` placeholders in both, so that the mock API and
the tests are written once. Each evaluation run can have its own database, cloned from a
seeded one (`clone_database`, `run_database`), as each used to have its own copy of the file.
"""

import datetime as dt
import json
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import URL, Connection, Engine, make_url

from chihozhwagroup import config

ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = ROOT / "alembic.ini"
SCHEMAS = ("world", "kb")
# Evaluation runs and tests make databases with these names, and only these are dropped.
RUN_PREFIX = "chihozhwa_run_"
TEST_PREFIX = "chihozhwa_t_"
DROP_ATTEMPTS = 40

metadata = sa.MetaData(
    naming_convention={
        "ix": "ix_%(table_name)s_%(column_0_N_name)s",
        "uq": "uq_%(table_name)s_%(column_0_N_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "pk": "pk_%(table_name)s",
    }
)


def _world(name: str, *items: Any) -> sa.Table:
    return sa.Table(name, metadata, *items, schema="world")


def _kb(name: str, *items: Any) -> sa.Table:
    return sa.Table(name, metadata, *items, schema="kb")


def _fk(column: str) -> sa.ForeignKey:
    return sa.ForeignKey(f"world.{column}")


TEXT, INT, BOOL, DATE, TIME = sa.Text, sa.Integer, sa.Boolean, sa.Date, sa.DateTime

# The mock world, as `mockdata` generates it. The columns are in the order of its rows.

customers = _world(
    "customers",
    sa.Column("customer_id", TEXT, primary_key=True),
    sa.Column("full_name", TEXT, nullable=False),
    sa.Column("date_of_birth", DATE, nullable=False),
    sa.Column("email", TEXT, nullable=False),
    sa.Column("town_id", TEXT, nullable=False),
    sa.Column("billing_postcode", TEXT, nullable=False),
    sa.Column("joined_on", DATE, nullable=False),
    sa.Column("bill_day", INT, nullable=False),
    sa.Column("pays_by", TEXT, nullable=False),
    sa.Column("paper_bill", BOOL, nullable=False),
    sa.Column("vulnerable", BOOL, nullable=False),
    sa.Column("marketing_opt_in", BOOL, nullable=False),
    sa.CheckConstraint("pays_by in ('direct_debit', 'card')", name="pays_by"),
    sa.Index(None, "full_name"),
)
mobile_lines = _world(
    "mobile_lines",
    sa.Column("line_id", TEXT, primary_key=True),
    sa.Column("customer_id", TEXT, _fk("customers.customer_id"), nullable=False, index=True),
    sa.Column("phone_number", TEXT, nullable=False, unique=True),
    sa.Column("plan_id", TEXT, nullable=False),
    sa.Column("status", TEXT, nullable=False),
    sa.Column("sim_type", TEXT, nullable=False),
    sa.Column("roaming_enabled", BOOL, nullable=False),
    sa.Column("international_calls_barred", BOOL, nullable=False),
    sa.Column("spend_cap_pence", INT, nullable=False),
    sa.Column("data_used_gb", sa.Double, nullable=False),
    sa.Column("device_id", TEXT),
    sa.Column("promotion_id", TEXT),
    sa.Column("contract_start", DATE, nullable=False),
    sa.Column("contract_end", DATE, nullable=False),
    sa.CheckConstraint("status in ('active', 'restricted', 'blocked')", name="status"),
    sa.CheckConstraint("sim_type in ('plastic', 'esim')", name="sim_type"),
)
broadband_services = _world(
    "broadband_services",
    sa.Column("service_id", TEXT, primary_key=True),
    sa.Column("customer_id", TEXT, _fk("customers.customer_id"), nullable=False, index=True),
    sa.Column("plan_id", TEXT, nullable=False),
    sa.Column("status", TEXT, nullable=False),
    sa.Column("postcode", TEXT, nullable=False),
    sa.Column("router_serial", TEXT, nullable=False, unique=True),
    sa.Column("last_line_test_mbps", INT, nullable=False),
    sa.Column("promotion_id", TEXT),
    sa.Column("contract_start", DATE, nullable=False),
    sa.Column("contract_end", DATE, nullable=False),
    sa.CheckConstraint("status in ('active', 'restricted')", name="status"),
)
# `service_ref` is a mobile line id or a broadband service id, so it has no foreign key.
subscriptions = _world(
    "subscriptions",
    sa.Column("service_ref", TEXT, primary_key=True),
    sa.Column("product_kind", TEXT, nullable=False),
    sa.Column("product_id", TEXT, primary_key=True),
    sa.Column("started_on", DATE, nullable=False),
    sa.CheckConstraint("product_kind in ('add-on', 'extra')", name="product_kind"),
)
bills = _world(
    "bills",
    sa.Column("bill_id", TEXT, primary_key=True),
    sa.Column("customer_id", TEXT, _fk("customers.customer_id"), nullable=False, index=True),
    sa.Column("bill_date", DATE, nullable=False),
    sa.Column("due_date", DATE, nullable=False),
    sa.Column("total_pence", INT, nullable=False),
    sa.Column("vat_included_pence", INT, nullable=False),
    sa.Column("status", TEXT, nullable=False),
    sa.Column("paid_on", DATE),
    sa.CheckConstraint("status in ('paid', 'due', 'overdue', 'disputed')", name="status"),
)
bill_items = _world(
    "bill_items",
    sa.Column("bill_id", TEXT, _fk("bills.bill_id"), primary_key=True),
    sa.Column("position", INT, primary_key=True),
    sa.Column("section", TEXT, nullable=False),
    sa.Column("service_ref", TEXT),
    sa.Column("description", TEXT, nullable=False),
    sa.Column("quantity", INT, nullable=False),
    sa.Column("amount_pence", INT, nullable=False),
    sa.Column("fact_id", TEXT),
)
outages = _world(
    "outages",
    sa.Column("outage_id", TEXT, primary_key=True),
    sa.Column("service", TEXT, nullable=False),
    sa.Column("town_id", TEXT, nullable=False),
    sa.Column("postcode_district", TEXT, nullable=False, index=True),
    sa.Column("planned", BOOL, nullable=False),
    sa.Column("started_at", TIME, nullable=False),
    sa.Column("expected_fix_at", TIME),
    sa.Column("resolved_at", TIME),
    sa.Column("cause", TEXT),
    sa.CheckConstraint("service in ('mobile', 'broadband')", name="service"),
)
tickets = _world(
    "tickets",
    sa.Column("ticket_id", TEXT, primary_key=True),
    sa.Column("customer_id", TEXT, _fk("customers.customer_id"), nullable=False, index=True),
    sa.Column("service_ref", TEXT),
    sa.Column("category", TEXT, nullable=False),
    sa.Column("priority", TEXT, nullable=False),
    sa.Column("status", TEXT, nullable=False),
    sa.Column("opened_at", TIME, nullable=False),
    sa.Column("first_response_due_at", TIME, nullable=False),
    sa.Column("resolution_due_at", TIME, nullable=False),
    sa.Column("resolved_at", TIME),
    sa.Column("summary", TEXT, nullable=False),
    sa.CheckConstraint("status in ('open', 'in_progress', 'resolved', 'closed')", name="status"),
)
# What `mockdata` built: one row, written by the seed.
world_build = _world(
    "build",
    sa.Column("id", INT, primary_key=True),
    sa.Column("seed", sa.BigInteger, nullable=False),
    sa.Column("as_of", DATE, nullable=False),
    sa.Column("facts_sha256", TEXT, nullable=False),
    sa.Column("content_sha256", TEXT, nullable=False),
    sa.Column("rows", JSONB, nullable=False),
    sa.Column("built_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    sa.CheckConstraint("id = 1", name="one_row"),
)

# What the mock customer API writes as tools are called.

sessions = _world(
    "sessions",
    sa.Column("token", TEXT, primary_key=True),
    sa.Column("customer_id", TEXT, _fk("customers.customer_id"), nullable=False, index=True),
    sa.Column("verified", BOOL, nullable=False),
    # Failed identity checks in this session. The lock counts them over all the customer's
    # sessions, so a new session does not buy more guesses.
    sa.Column("failed_attempts", INT, nullable=False),
    sa.Column(
        "opened_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
)
pending_actions = _world(
    "pending_actions",
    sa.Column("confirmation_id", TEXT, primary_key=True),
    # The order the changes were asked for in (SQLite's rowid did this in the file).
    sa.Column("seq", sa.BigInteger, sa.Identity(), nullable=False, unique=True),
    sa.Column("token", TEXT, _fk("sessions.token"), nullable=False, index=True),
    sa.Column("customer_id", TEXT, _fk("customers.customer_id"), nullable=False, index=True),
    sa.Column("tool", TEXT, nullable=False),
    sa.Column("arguments", JSONB, nullable=False),
    sa.Column("summary", TEXT, nullable=False),
    sa.Column("status", TEXT, nullable=False),
    sa.Column("result", JSONB),
    sa.CheckConstraint("status in ('pending', 'completed', 'declined')", name="status"),
)
# A completed change whose result the agent has already been told.
reported_actions = _world(
    "reported_actions",
    sa.Column("confirmation_id", TEXT, _fk("pending_actions.confirmation_id"), primary_key=True),
)
tool_calls = _world(
    "tool_calls",
    sa.Column("call_id", sa.BigInteger, sa.Identity(), primary_key=True),
    # A call with no session or an unknown token is logged with neither.
    sa.Column("token", TEXT, _fk("sessions.token"), index=True),
    sa.Column("customer_id", TEXT, _fk("customers.customer_id")),
    sa.Column("tool", TEXT, nullable=False),
    sa.Column("arguments", JSONB, nullable=False),
    sa.Column("http_status", INT, nullable=False),
    sa.Column("outcome", TEXT, nullable=False),
    sa.Column(
        "called_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
)
engineer_visits = _world(
    "engineer_visits",
    sa.Column("visit_id", TEXT, primary_key=True),
    sa.Column("customer_id", TEXT, _fk("customers.customer_id"), nullable=False),
    sa.Column("service_id", TEXT, _fk("broadband_services.service_id"), nullable=False),
    sa.Column("visit_date", DATE, nullable=False),
    sa.Column("slot_start_hour", INT, nullable=False),
)
sim_orders = _world(
    "sim_orders",
    sa.Column("order_id", TEXT, primary_key=True),
    sa.Column("line_id", TEXT, _fk("mobile_lines.line_id"), nullable=False, index=True),
    sa.Column("delivery", TEXT, nullable=False),
    sa.Column("reason", TEXT, nullable=False),
    sa.Column("fee_pence", INT, nullable=False),
)
handoffs = _world(
    "handoffs",
    sa.Column("handoff_id", TEXT, primary_key=True),
    sa.Column("customer_id", TEXT, _fk("customers.customer_id"), nullable=False, index=True),
    sa.Column("team", TEXT, nullable=False),
    sa.Column("summary", TEXT, nullable=False),
    sa.Column("staffed_now", BOOL, nullable=False),
    sa.Column("made_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
)
network_refreshes = _world(
    "network_refreshes",
    sa.Column("refresh_id", sa.BigInteger, sa.Identity(), primary_key=True),
    sa.Column("line_id", TEXT, _fk("mobile_lines.line_id"), nullable=False),
)

# The tables `mockdata` fills, in an order that respects their foreign keys.
GENERATED = (
    customers,
    mobile_lines,
    broadband_services,
    subscriptions,
    bills,
    bill_items,
    outages,
    tickets,
)
# The tables the mock API writes, children first, so they can be emptied in this order.
STATE = (
    reported_actions,
    pending_actions,
    tool_calls,
    engineer_visits,
    sim_orders,
    handoffs,
    network_refreshes,
    sessions,
)

# The knowledge base. A document's id is its path's stem under `docs/`; its path is the
# one `kb.build` writes, relative to the knowledge-base folder, which retrieval uses as
# the hit's id. `body` is the file as written (PDFs included); `text` is what a reader of
# it sees, as `retrieval.read_document` reads it.

documents = _kb(
    "documents",
    sa.Column("doc_id", TEXT, primary_key=True),
    sa.Column("path", TEXT, nullable=False, unique=True),
    sa.Column("format", TEXT, nullable=False),
    sa.Column("body", sa.LargeBinary, nullable=False),
    sa.Column("text", TEXT, nullable=False),
    sa.Column("sha256", TEXT, nullable=False),
    sa.CheckConstraint("format in ('html', 'markdown', 'text', 'pdf')", name="format"),
)
# The answer key: never read by search.
manifest = _kb(
    "manifest",
    sa.Column("doc_id", TEXT, sa.ForeignKey("kb.documents.doc_id"), primary_key=True),
    sa.Column("family", TEXT, nullable=False, index=True),
    sa.Column("title", TEXT, nullable=False),
    sa.Column("audience", TEXT, nullable=False),
    sa.Column("status", TEXT, nullable=False),
    sa.Column("describes_day", DATE, nullable=False),
    sa.Column("shows_date", DATE),
    sa.CheckConstraint("status in ('current', 'stale')", name="status"),
)
statements = _kb(
    "statements",
    sa.Column("doc_id", TEXT, sa.ForeignKey("kb.manifest.doc_id"), primary_key=True),
    sa.Column("atom", TEXT, primary_key=True),
    sa.Column("position", INT, nullable=False),
    sa.Column("value", JSONB, nullable=False),
    sa.Column("true_today", BOOL, nullable=False),
    # For a list value, the items the document covers when it does not cover them all.
    sa.Column("part", JSONB),
    sa.Index(None, "atom"),
)
mentions = _kb(
    "mentions",
    sa.Column("doc_id", TEXT, sa.ForeignKey("kb.manifest.doc_id"), primary_key=True),
    sa.Column("position", INT, primary_key=True),
    sa.Column("atom", TEXT, nullable=False),
    sa.Column("value", JSONB, nullable=False),
)
kb_build = _kb(
    "build",
    sa.Column("id", INT, primary_key=True),
    sa.Column("summary", JSONB, nullable=False),
    sa.Column("built_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    sa.CheckConstraint("id = 1", name="one_row"),
)
KB_TABLES = (documents, manifest, statements, mentions, kb_build)


# Engines and databases


def is_postgres(target: object) -> bool:
    return isinstance(target, str) and target.startswith("postgresql")


def make_engine(url: str, schema: str = "world", **options: Any) -> Engine:
    """An engine whose unqualified table names are the `schema`'s, then `public`'s."""
    return sa.create_engine(
        url,
        pool_pre_ping=True,
        connect_args={"options": f"-csearch_path={schema},public"},
        **options,
    )


NAME = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


def database_name(url: str) -> str:
    name = make_url(url).database
    if not name:
        raise ValueError("The database URL names no database.")
    return name


def with_database(url: str, name: str) -> str:
    """The same server and role, another database. The password is kept, never shown."""
    return make_url(url).set(database=name).render_as_string(hide_password=False)


def _checked(name: str) -> str:
    if not NAME.match(name):
        raise ValueError(f"{name!r} is not a database name this project makes.")
    return name


@contextmanager
def _server(url: str) -> Iterator[Connection]:
    """A connection outside any transaction, for CREATE and DROP DATABASE. It goes through
    the database the URL names, which must exist; the role needs CREATEDB."""
    engine = sa.create_engine(url, isolation_level="AUTOCOMMIT", poolclass=sa.NullPool)
    try:
        with engine.connect() as connection:
            yield connection
    finally:
        engine.dispose()


def database_exists(url: str, name: str) -> bool:
    with _server(url) as connection:
        found = connection.execute(
            sa.text("select 1 from pg_database where datname = :name"), {"name": name}
        ).first()
    return found is not None


def create_database(url: str, name: str, template: str | None = None) -> str:
    """Make an empty database (or a copy of `template`) on the server of `url`; its URL.

    A template copy is a file copy: quick, but PostgreSQL refuses it while anyone else is
    connected to the template, so a template is not one a server is using.
    """
    _checked(name)
    sql = f'create database "{name}"'
    if template is not None:
        sql += f' template "{_checked(template)}" strategy file_copy'
    with _server(url) as connection:
        connection.exec_driver_sql(sql)
    return with_database(url, name)


def drop_database(url: str) -> None:
    """Drop the database `url` names, closing any connection to it. Only a database this
    project makes for a run or a test can be dropped this way."""
    name = _checked(database_name(url))
    if not name.startswith((RUN_PREFIX, TEST_PREFIX)):
        raise ValueError(f"{name} is not a run or test database, so it is not dropped here.")
    # Connect through another database: one cannot drop the database it is connected to.
    maintenance = with_database(url, "postgres")
    # FORCE closes the role's own connections, but not an autovacuum worker, which runs as
    # the server's superuser and reads a database just filled or copied. Such a worker
    # ends within seconds, so the drop is tried again for a while before giving up.
    for attempt in range(DROP_ATTEMPTS):
        try:
            with _server(maintenance) as connection:
                connection.exec_driver_sql(f'drop database if exists "{name}" with (force)')
            return
        except sa.exc.DBAPIError as error:
            busy = getattr(error.orig, "sqlstate", None) in ("42501", "55006")
            if not busy or attempt == DROP_ATTEMPTS - 1:
                raise
            time.sleep(0.5)


def clone_database(source_url: str, name: str) -> str:
    """A copy of the database `source_url` names, called `name`, on the same server."""
    return create_database(
        with_database(source_url, "postgres"), name, template=database_name(source_url)
    )


def run_database(run: str, source_url: str | None = None, replace: bool = False) -> str:
    """A database of its own for an evaluation run, cloned from `source_url` (by default the
    app's database, which must be seeded and not in use), and its URL.

    It is named `chihozhwa_run_` and the run's name made safe, so the same run name gives
    the same database. It is the PostgreSQL form of copying the world into a run's folder:
    what the run's tools change stays in it. With `replace` an existing one is dropped
    first; without, an existing one stops the call, so a finished run is never written over.
    """
    source = source_url or config.database_url()
    slug = re.sub(r"[^a-z0-9_]+", "_", run.lower()).strip("_")
    name = _checked((RUN_PREFIX + slug)[:63])
    target = with_database(source, name)
    if database_exists(with_database(source, "postgres"), name):
        if not replace:
            raise SystemExit(f"The run database {name} exists already.")
        drop_database(target)
    return clone_database(source, name)


def scratch_name(prefix: str = TEST_PREFIX) -> str:
    return _checked(f"{prefix}{uuid.uuid4().hex[:12]}")


def alembic_config(url: str) -> Any:
    """Alembic's settings for the database `url` names; the URL is never written to a file."""
    from alembic.config import Config

    settings = Config(str(ALEMBIC_INI))
    settings.set_main_option("script_location", str(ROOT / "migrations"))
    settings.attributes["url"] = url
    return settings


def migrate(url: str, revision: str = "head") -> None:
    """Bring the database's schemas to `revision` with Alembic."""
    from alembic import command

    command.upgrade(alembic_config(url), revision)


# One way to run SQL on a world, in PostgreSQL or in a SQLite file


class Row(dict[str, Any]):
    """A row read by name or by position, as `sqlite3.Row` is.

    Dates and times come back as the ISO text the SQLite file holds (times to the minute,
    which is all `mockdata` writes), so a value reads the same from either database.
    """

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return list(self.values())[key]
        return super().__getitem__(key)


def _plain(value: Any) -> Any:
    if isinstance(value, dt.datetime):
        return value.isoformat(timespec="minutes")
    if isinstance(value, dt.date):
        return value.isoformat()
    return value


class Rows:
    def __init__(self, rows: list[Row]) -> None:
        self.rows = rows

    def fetchone(self) -> Row | None:
        return self.rows[0] if self.rows else None

    def fetchall(self) -> list[Row]:
        return self.rows

    def __iter__(self) -> Iterator[Row]:
        return iter(self.rows)


class Database:
    """A world database: a PostgreSQL URL, or a path to a SQLite file `mockdata` built.

    SQL is written once, with `?` placeholders, in the part of SQL both understand.
    Outside `transaction()` each statement commits by itself; inside it, the statements of
    the thread that opened it share one transaction.
    """

    def __init__(self, target: str | Path) -> None:
        self.postgres = is_postgres(target)
        self._local = threading.local()
        if self.postgres:
            self.engine: Engine | None = make_engine(str(target))
            self.sqlite: sqlite3.Connection | None = None
        else:
            self.engine = None
            self.sqlite = sqlite3.connect(target, check_same_thread=False, isolation_level=None)
            self.sqlite.row_factory = sqlite3.Row
        # What orders the rows of a table by when they were written.
        self.rowid = "seq" if self.postgres else "rowid"

    @property
    def dialect(self) -> str:
        return "postgresql" if self.postgres else "sqlite"

    @staticmethod
    def _driver_sql(sql: str) -> str:
        return sql.replace("%", "%%").replace("?", "%s")

    def execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        if self.sqlite is not None:
            return self.sqlite.execute(sql, tuple(params))
        connection: Connection | None = getattr(self._local, "connection", None)
        if connection is not None:
            return self._run(connection, sql, params)
        assert self.engine is not None
        with self.engine.begin() as own:
            return self._run(own, sql, params)

    def _run(self, connection: Connection, sql: str, params: Sequence[Any]) -> Rows:
        result = connection.exec_driver_sql(self._driver_sql(sql), tuple(params))
        if not result.returns_rows:
            return Rows([])
        names = list(result.keys())
        return Rows([Row(zip(names, map(_plain, row), strict=True)) for row in result])

    def from_json(self, value: Any) -> Any:
        """A JSON column's value: text in a SQLite file, already parsed from PostgreSQL."""
        return value if self.postgres or value is None else json.loads(value)

    def executescript(self, script: str) -> None:
        if self.sqlite is None:
            raise TypeError("A script is run on a SQLite file only; PostgreSQL has migrations.")
        self.sqlite.executescript(script)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Every statement inside is committed together, or none is."""
        if getattr(self._local, "open", False):
            yield  # already inside one
            return
        self._local.open = True
        try:
            if self.sqlite is not None:
                self.sqlite.execute("begin")
                try:
                    yield
                except BaseException:
                    self.sqlite.execute("rollback")
                    raise
                self.sqlite.execute("commit")
            else:
                assert self.engine is not None
                with self.engine.begin() as connection:
                    self._local.connection = connection
                    try:
                        yield
                    finally:
                        self._local.connection = None
        finally:
            self._local.open = False

    def close(self) -> None:
        if self.sqlite is not None:
            self.sqlite.close()
        if self.engine is not None:
            self.engine.dispose()


def url_without_password(url: str | URL) -> str:
    """A URL fit to print or log."""
    return make_url(url).render_as_string(hide_password=True)
