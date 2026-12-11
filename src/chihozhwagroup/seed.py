"""Fill the database with the mock world and the knowledge base, from the facts.

It brings the schemas to the latest migration, empties `world` and `kb`, and fills them
from the same generators the files come from: `mockdata` for the world (the same
customers, ids and values as `customers.sqlite` built with the same seed and count) and
`kb` for the documents (the same files, read the way search reads them). Run again, it
gives the same rows. The `app` schema (admins, conversations) is left as it is.

Emptying the world also empties what the mock API wrote (sessions, pending changes,
hand-offs, the log of calls). Where another table points at the world, it stops unless
`--cascade` is given, which empties those tables too.

Run with: uv run python -m chihozhwagroup.seed
"""

import argparse
import json
import tempfile
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from sqlalchemy.engine import Connection

from chihozhwagroup import db, kb, mockdata
from chihozhwagroup.config import data_path, database_url
from chihozhwagroup.retrieval import read_document


def _copy(connection: Connection, table: sa.Table, rows: Iterable[Sequence[Any]]) -> int:
    """Write rows into a table with COPY, in the table's column order."""
    written = [column for column in table.columns if column.server_default is None]
    columns = [column.name for column in written]
    flags = [isinstance(column.type, sa.Boolean) for column in written]
    raw = connection.connection.driver_connection
    assert raw is not None
    count = 0
    with raw.cursor() as cursor:
        target = f'{table.schema}."{table.name}" ({", ".join(columns)})'
        with cursor.copy(f"copy {target} from stdin") as copy:
            for row in rows:
                values = zip(row, flags, strict=True)
                copy.write_row([bool(v) if flag and v is not None else v for v, flag in values])
                count += 1
    return count


def _empty(connection: Connection, tables: Sequence[sa.Table], cascade: bool) -> None:
    names = ", ".join(f'{table.schema}."{table.name}"' for table in tables)
    connection.exec_driver_sql(
        f"truncate {names} restart identity" + (" cascade" if cascade else "")
    )


def seed_world(
    connection: Connection,
    facts_dir: Path,
    customers: int = mockdata.DEFAULT_CUSTOMERS,
    seed: int = mockdata.DEFAULT_SEED,
    cascade: bool = False,
) -> dict:
    """Empty `world` and fill it from `mockdata`'s generator. Returns what was built."""
    builder = mockdata.generate(facts_dir, customers, seed)
    _empty(connection, (db.world_build, *db.STATE, *reversed(db.GENERATED)), cascade)
    for table in db.GENERATED:
        _copy(connection, table, builder.rows[table.name])
    described = mockdata.describe(builder, facts_dir, seed)
    connection.execute(
        db.world_build.insert().values(
            id=1,
            seed=seed,
            as_of=builder.today,
            facts_sha256=described["facts_sha256"],
            content_sha256=described["content_sha256"],
            rows=described["rows"],
        )
    )
    return described


def kb_rows(out_dir: Path) -> Iterable[dict]:
    """The documents `kb.build` wrote into `out_dir`, each with its manifest record."""
    for line in (out_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        path = out_dir / record["path"]
        yield record | {"body": path.read_bytes(), "text": read_document(path)}


def seed_kb(
    connection: Connection, facts_dir: Path, seed: int = kb.DEFAULT_SEED, cascade: bool = False
) -> dict:
    """Empty `kb` and fill it from the documents `kb.build` writes, built in a scratch folder."""
    with tempfile.TemporaryDirectory(prefix="kb-") as scratch:
        out = Path(scratch)
        summary = kb.build(facts_dir, out, seed)
        records = list(kb_rows(out))
    _empty(connection, list(reversed(db.KB_TABLES)), cascade)
    _copy(
        connection,
        db.documents,
        ((r["doc_id"], r["path"], r["format"], r["body"], r["text"], r["sha256"]) for r in records),
    )
    _copy(
        connection,
        db.manifest,
        (
            (
                r["doc_id"],
                r["family"],
                r["title"],
                r["audience"],
                r["status"],
                r["describes_day"],
                r["shows_date"],
            )
            for r in records
        ),
    )
    _copy(
        connection,
        db.statements,
        (
            (
                r["doc_id"],
                s["atom"],
                i,
                json.dumps(s["value"], ensure_ascii=False),
                s["true_today"],
                None if s["part"] is None else json.dumps(s["part"], ensure_ascii=False),
            )
            for r in records
            for i, s in enumerate(r["states"])
        ),
    )
    _copy(
        connection,
        db.mentions,
        (
            (r["doc_id"], i, m["atom"], json.dumps(m["value"], ensure_ascii=False))
            for r in records
            for i, m in enumerate(r["mentions_earlier"])
        ),
    )
    connection.execute(db.kb_build.insert().values(id=1, summary=summary))
    return summary


def seed(
    url: str,
    facts_dir: Path,
    customers: int = mockdata.DEFAULT_CUSTOMERS,
    world_seed: int = mockdata.DEFAULT_SEED,
    kb_seed: int = kb.DEFAULT_SEED,
    with_kb: bool = True,
    cascade: bool = False,
    migrate: bool = True,
) -> dict:
    """Migrate, then fill `world` (and `kb`) in one transaction. Returns what was built."""
    if migrate:
        db.migrate(url)
    engine = db.make_engine(url)
    try:
        with engine.begin() as connection:
            try:
                done = {"world": seed_world(connection, facts_dir, customers, world_seed, cascade)}
                if with_kb:
                    done["kb"] = seed_kb(connection, facts_dir, kb_seed, cascade)
            except sa.exc.NotSupportedError as error:
                raise SystemExit(
                    "Another table points at the world or the knowledge base, so they were not "
                    "emptied. Give --cascade to empty that table too. "
                    f"PostgreSQL said: {error.orig}"
                ) from None
    finally:
        engine.dispose()
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--database-url",
        help="the database to fill (default: CHIHOZHWA_DATABASE_URL); it must exist",
    )
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--customers", type=int, default=mockdata.DEFAULT_CUSTOMERS)
    parser.add_argument("--seed", type=int, default=mockdata.DEFAULT_SEED)
    parser.add_argument("--kb-seed", type=int, default=kb.DEFAULT_SEED)
    parser.add_argument("--no-kb", action="store_true", help="fill the world only")
    parser.add_argument(
        "--cascade", action="store_true", help="also empty tables that point at the world"
    )
    parser.add_argument(
        "--template",
        help="then copy the seeded database to a new database of this name, as a template "
        "for run databases (`db.run_database`); it must not exist yet",
    )
    args = parser.parse_args()
    url = args.database_url or database_url()
    started = time.monotonic()
    done = seed(
        url, args.facts, args.customers, args.seed, args.kb_seed, not args.no_kb, args.cascade
    )
    if args.template:
        done["template"] = db.database_name(db.clone_database(url, args.template))
    done["database"] = db.url_without_password(url)
    done["seconds"] = round(time.monotonic() - started, 1)
    print(json.dumps(done, indent=2, default=str))


if __name__ == "__main__":
    main()
