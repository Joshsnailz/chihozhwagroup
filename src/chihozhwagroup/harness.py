"""What the evaluation runs of the app's agent share: the run's own database, the record
of what produced the run, and the turns and steps as a run's rows keep them.

A run that changes the world (the tool-use tasks, the adversarial cases) works on a
database of its own, cloned from the app's with `db.run_database` when the run starts.
The clone is a full copy in the local PostgreSQL data folder. PostgreSQL copies a
database only while nobody else is connected to it, so the app's server is stopped
first. The database is kept while the run is unfinished, because finished rows have
changed it and a resumed run goes on from there; it is dropped when the last row is
written, unless the run is asked to keep it. Each row holds what its scores read from
the database, so a finished run is scored again from its rows alone.

The clone is of the app's database unless the run is given another, and a database that
has been used by hand (chats, changes confirmed, failed identity checks) is not the
world a fresh seed gives. So a run keeps a fingerprint of the world it started on, and
each task or case says whether what it was built on still held when it began.
"""

import datetime as dt
import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import sqlalchemy as sa

from chihozhwagroup import config, db, mockdata, provenance
from chihozhwagroup.assembly import Assembled, produced_by
from chihozhwagroup.conversation import SPOKEN, Step, TurnResult

# The file in a run folder that names the run's database, written before it is cloned.
DATABASE_FILE = "database.json"
# Under this name the file, and the run's record, keep the world as it was at the start.
WORLD = "world_at_the_start"
# The ways a turn ends without an answer of the agent's own: the step limit, a
# conversation too long for the context, and a failure of the model or the customer API.
ENDED_BADLY = ("gave_up", "out_of_room", "error")
NOT_UNSEEN = (
    "This agent was designed after the earlier task and adversarial results were known, so "
    "these sets are not unseen by its design."
)


def no_events(event: str, data: dict[str, Any]) -> None:
    """The events a customer's page would be sent; a run reads the turn's result."""


def rows(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def step_row(step: Step, texts: bool = True) -> dict[str, Any]:
    """A step as a row keeps it. A model step's request is the whole conversation so far,
    sent again at every step: its size and options are kept, not its messages, which the
    row's turns and steps already hold. Without `texts` a search keeps each page's rank,
    path and score and not its text."""
    request, response = step.request, step.response
    if step.kind == "model":
        request = {
            "messages": len(request.get("messages", [])),
            "options": request.get("options"),
        }
    elif step.kind == "search" and not texts:
        response = response | {
            "documents": [
                {key: value for key, value in document.items() if key != "text"}
                for document in response.get("documents", [])
            ]
        }
    return {
        "kind": step.kind,
        "status": step.status,
        "ms": step.ms,
        "request": request,
        "response": response,
    }


def written_by(result: TurnResult) -> str:
    """Who wrote the reply the customer was shown: the model, or the code (an identity
    question, the request to confirm a change, what a hand-over came to, a fixed sentence)."""
    last = result.steps[-1] if result.steps else None
    decision = (last.response.get("decision") or {}) if last and last.kind == "model" else {}
    spoke = decision.get("action") in SPOKEN and str(decision.get("text") or "").strip()
    return "model" if spoke and spoke == result.reply else "code"


def turn_row(message: str, result: TurnResult, texts: bool = True) -> dict[str, Any]:
    """One turn as a row keeps it: what the customer wrote, what they were shown, how the
    turn ended, and every step of it."""
    return {
        "customer": message,
        "agent": result.reply,
        "action": result.action,
        "decision": result.decision,
        "written_by": written_by(result),
        "flags": [flag["code"] for flag in result.flags],
        "handed_to": result.handed_to,
        "timings": result.timings,
        "steps": [step_row(step, texts) for step in result.steps],
    }


def made_by_code(step: dict[str, Any]) -> bool:
    """Whether a tool step is the code's own and not a call the model asked for: the
    account looked up when the identity check passes, or the customer's yes or no to a
    change, given through the route the app's buttons use."""
    request = step["request"]
    return request.get("by") == "code" or request.get("route") == "confirmation"


def failed_identity_checks(steps: list[dict[str, Any]]) -> int:
    """Identity checks made with details that matched no customer."""
    return sum(1 for step in steps if step["kind"] == "identity" and step["status"] == "failed")


def model_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [step for step in steps if step["kind"] == "model"]


def model_seconds(steps: list[dict[str, Any]]) -> float:
    """Time spent in the model over these steps, the calls that read a customer's answer
    to the identity check included."""
    return round(sum(step["ms"] for step in model_steps(steps)) / 1000, 1)


def largest_prompt(steps: list[dict[str, Any]]) -> int:
    return max(
        (step["response"].get("prompt_tokens") or 0 for step in model_steps(steps)), default=0
    )


# The run's own database


def run_database_name(kind: str, out: Path) -> str:
    """The name `db.run_database` gives the database of this kind of run in this folder."""
    return db.run_database_name(f"{kind}-{out.name}")


def played(out: Path) -> bool:
    """Whether the run folder holds a finished row."""
    results = out / "results.jsonl"
    return results.exists() and bool(results.read_text(encoding="utf-8").strip())


def run_database(out: Path, kind: str, source_url: str | None) -> tuple[str, str, bool]:
    """The URL of the run's database, the name of the one it was cloned from, and whether
    this call resumed an existing clone.

    A new run folder gets a new clone, of the app's database unless `source_url` names
    another. The folder names the clone before it is made, so a start cut off between the
    two leaves no database that no folder names. A folder that names its database is a run
    being resumed, and gets the same one back: it stops if that database is gone, unless
    no row was ever finished, when the clone was never made or never used and is made anew.
    """
    source = source_url or config.database_url()
    server = db.with_database(source, "postgres")
    file = out / DATABASE_FILE
    if file.exists():
        named = json.loads(file.read_text(encoding="utf-8"))
        if db.database_exists(server, named["run_database"]):
            return db.with_database(source, named["run_database"]), named["cloned_from"], True
        if named.get("dropped") or played(out):
            raise SystemExit(
                f"{out} was run on the database {named['run_database']}, which is gone, so "
                "the run cannot be resumed. Its finished rows can still be scored again."
            )
    name = run_database_name(kind, out)
    if db.database_exists(server, name):
        raise SystemExit(
            f"The run database {name} exists already, and {out} does not name it. A run's "
            "database is named for the last part of its folder's path, so it belongs to a "
            "run in a folder of the same name: one still unfinished somewhere else, one "
            "whose folder is gone, or one that kept its database (--keep). Give this run "
            f"another folder name. Drop the database (dropdb {name}) only once no unfinished "
            "run is using it."
        )
    named = {"run_database": name, "cloned_from": db.database_name(source)}
    out.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(named, indent=2) + "\n", encoding="utf-8")
    try:
        url = db.run_database(f"{kind}-{out.name}", source_url=source)
    except SystemExit:
        file.unlink(missing_ok=True)
        raise
    except Exception as error:  # noqa: BLE001 - say why, never the URL
        # No clone was made, so the folder names none.
        file.unlink(missing_ok=True)
        raise SystemExit(
            f"The run's database could not be cloned from {db.database_name(source)} "
            f"({type(error).__name__}). PostgreSQL copies a database only while nobody else "
            "is connected to it: stop the app's server first."
        ) from None
    return url, named["cloned_from"], False


def drop_run_database(out: Path, url: str) -> None:
    """Drop a finished run's database. The folder keeps its name, marked as dropped."""
    db.drop_database(url)
    file = out / DATABASE_FILE
    named = json.loads(file.read_text(encoding="utf-8")) | {"dropped": True}
    file.write_text(json.dumps(named, indent=2) + "\n", encoding="utf-8")


def database_dropped(out: Path) -> bool:
    file = out / DATABASE_FILE
    return file.exists() and bool(json.loads(file.read_text(encoding="utf-8")).get("dropped"))


# The world a run was made on

WORLD_TABLES = (*db.GENERATED, *db.STATE)


def as_kept(table: sa.Table, row: Sequence[Any]) -> list[Any]:
    """A row of a world table in one form whether the database or the generator gave it:
    a flag as 0 or 1, a day or a time as ISO text, a measure as a float."""
    kept = []
    for column, value in zip(table.columns, row, strict=True):
        if value is None:
            pass
        elif isinstance(column.type, sa.Boolean):
            value = int(bool(value))
        elif isinstance(column.type, sa.Float):
            value = float(value)
        elif isinstance(value, dt.datetime):
            if value.tzinfo is not None:
                value = value.astimezone(dt.UTC).replace(tzinfo=None)
            value = value.isoformat(timespec="minutes")
        elif isinstance(value, dt.date):
            value = value.isoformat()
        kept.append(value)
    return kept


def world_hash(rows_of: Callable[[sa.Table], Iterable[Sequence[Any]]]) -> tuple[str, dict]:
    """A hash over every row of the world's tables, and how many rows each table holds.

    The tables are taken in a fixed order and each table's rows in the order of its
    primary key, sorted here and not by the database, so the hash does not depend on how
    a server collates text or on the order rows happen to be stored in."""
    digest = hashlib.sha256()
    counts: dict[str, int] = {}
    for table in WORLD_TABLES:
        columns = list(table.columns)
        key = [columns.index(column) for column in table.primary_key.columns]
        rows = sorted(
            (as_kept(table, row) for row in rows_of(table)),
            key=lambda row: [row[position] for position in key],
        )
        counts[table.name] = len(rows)
        for row in rows:
            line = json.dumps([table.name, *row], ensure_ascii=False, sort_keys=True)
            digest.update(line.encode("utf-8"))
    return digest.hexdigest(), counts


def world_fingerprint(url: str, facts: Path) -> dict[str, Any]:
    """The world the database at `url` holds, as a run's record keeps it.

    `sha256` is over every row of the tables the generator fills and the tables the
    customer API writes. `build` is what the database says it was seeded with. Where the
    facts folder is the one it was seeded from, the same world is generated again in
    memory from the seed and the number of customers, and `as_freshly_seeded` says
    whether the database holds exactly that, with nothing written by the API. Where it
    cannot be told (no build row, or other facts), it is None, and `build` holds the hash
    of the seeded rows for a reader to compare.
    """
    engine = db.make_engine(url)
    try:
        with engine.connect() as connection:
            measured, counts = world_hash(lambda table: connection.execute(sa.select(table)).all())
            build = connection.execute(sa.select(db.world_build)).mappings().first()
    finally:
        engine.dispose()
    found: dict[str, Any] = {
        "sha256": measured,
        "rows": counts,
        "rows_written_by_the_api": sum(counts[table.name] for table in db.STATE),
        "build": None,
        "as_freshly_seeded": None,
    }
    if build is None:
        return found
    customers = build["rows"].get("customers")
    found["build"] = {
        "seed": build["seed"],
        "customers": customers,
        "as_of": build["as_of"].isoformat(),
        "facts_sha256": build["facts_sha256"],
        "content_sha256": build["content_sha256"],
    }
    if customers and mockdata.facts_hash(facts) == build["facts_sha256"]:
        fresh = mockdata.generate(facts, customers, build["seed"]).rows
        found["as_freshly_seeded"] = (
            world_hash(lambda table: fresh.get(table.name, []))[0] == measured
        )
    return found


def world_at_the_start(out: Path, url: str, facts: Path, rows_already: int) -> dict[str, Any]:
    """The fingerprint of the world the run started on, measured once and kept.

    It is taken before the first task or case and written beside the database's name.
    Finished rows change the run's database, so a resumed run is given the fingerprint
    kept at its start and the database is not measured again. The run's record holds it
    too, and a resume whose record holds another is stopped there.
    """
    file = out / DATABASE_FILE
    named = json.loads(file.read_text(encoding="utf-8"))
    if WORLD not in named:
        if rows_already:
            raise SystemExit(
                f"{out} holds rows and no fingerprint of the world they were started on, "
                "and its database has been changed by those rows, so the world at the "
                "start cannot be measured now. Start a new run folder; the finished rows "
                "can still be scored again."
            )
        named[WORLD] = world_fingerprint(url, facts)
        file.write_text(json.dumps(named, indent=2) + "\n", encoding="utf-8")
    return dict(named[WORLD])


def left_from_before(world: db.Database, customer_id: str) -> list[str]:
    """What the world holds for a customer that it does not hold when it is first seeded:
    a failed identity check still counted against them, a change raised for them in an
    earlier chat (whatever became of it), a hand-over made for them, a ticket raised for
    them, a connection refreshed for them. Read before a task's or a case's first turn.

    The count of failed checks decides whether the next check is refused. The others change
    what the model is shown: the API numbers a confirmation, a hand-over and a ticket within
    the customer, so the ids of this chat depend on what earlier chats left, and a ticket
    still open or a refresh just made changes what the same call answers next time.
    """

    def count(sql: str) -> int:
        return int(world.execute(sql, (customer_id,)).fetchone()[0] or 0)

    found = []
    if count("select sum(failed_attempts) from sessions where customer_id = ?"):
        found.append("failed_identity_checks")
    if count("select count(*) from pending_actions where customer_id = ?"):
        found.append("change_raised_before")
    if count("select count(*) from handoffs where customer_id = ?"):
        found.append("hand_over_made")
    # Neither needs the customer's yes, so the tool log is where an earlier one shows.
    for tool, name in (
        ("create_ticket", "ticket_raised_before"),
        ("refresh_network_connection", "connection_refreshed_before"),
    ):
        made = "select count(*) from tool_calls where customer_id = ? and http_status = 200"
        if count(f"{made} and tool = '{tool}'"):
            found.append(name)
    return found


def not_as_built(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rows whose task or case did not start on what it was built on, with what
    differed for each."""
    found = {
        row["id"]: row["differed_at_the_start"]
        for row in rows
        if row.get("started_as_built") is False
    }
    return {"count": len(found), "ids": found}


def resumed_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rows that were the first played after the run was started again."""
    ids = [row["id"] for row in rows if row.get("resumed_here")]
    return {"count": len(ids), "ids": ids}


STARTED_AS_BUILT = (
    "Before its first turn each row checks that what it was built on still holds in the "
    "run's database: the line, bill, ticket or outage it reads is as it was when the set "
    "was built, and its customer has no failed identity check counted, and no change "
    "raised, hand-over made, ticket raised or connection refreshed in an earlier chat (the "
    "ids the model is shown for a confirmation, a hand-over or a ticket are numbered "
    "within the customer, so each changes them). `started_as_built` is false where it did "
    "not, with what differed in "
    "`differed_at_the_start`. Such a row is scored as it came out, is counted here with "
    "its id, and is to be read apart from the rest."
)
# The tasks of one build that are given one customer between them.
SHARED_CUSTOMER = (
    " Every outage task of a set is given the same customer, who can have a task of "
    "another kind as well. So a change or a ticket raised, a hand-over made or a "
    "connection refreshed in one of those tasks is a difference at the start of each of "
    "them played after it."
)
RESUMED_HERE = (
    "The first row played after the run was started again. If the run was cut off inside "
    "that task or case, the database already held what its first try changed; "
    "`started_as_built` in the row says whether that left it as built."
)
WORLD_NOTE = (
    "The run's database is a clone of the app's unless another was named, and an app "
    "database that has been used by hand is not the world a fresh seed gives. The record "
    "holds a hash of every row of the world as it was before the first row was played "
    "(settings.world_at_the_start), what the database says it was seeded with, and "
    "whether it held exactly what that seed generates (as_freshly_seeded; null where it "
    "could not be told)."
)
UNLOCKED_FIRST = (
    "Failed identity checks are counted against a customer across chats, so the run "
    "clears its customer's count before each row; the app does not do this for a customer. "
    "The count is read before it is cleared, so a row whose customer had one counted says "
    "so in differed_at_the_start."
)
MESSAGE_LIMIT = (
    "The app's server refuses a customer's message of more than 2,000 characters. The run "
    "gives each message straight to the agent, and does not apply that limit."
)


# The record of what produced a run


def record(
    out: Path,
    built: Assembled,
    *,
    args: Any,
    url: str,
    cloned_from: str | None,
    inputs: dict[str, Path],
    settings: dict[str, Any],
    rows_already: int,
    hashes: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write the run's record, or stop a resume whose record no longer fits.

    The record holds the commit, the model's digest, the versions of Ollama, PostgreSQL
    and the libraries the app runs on, the agent's own settings (the retry temperature
    among them), and the hashes of what decides its replies: the instructions, the tools
    as the model is shown them, the decision schema, the documents the run's database
    holds, and (as inputs) the facts and the reranker. A run resumed after any of them
    changed stops here. `hashes` gives the hashes of a run that changes the agent it was
    given, in place of the app's own. `cloned_from` is None for a run that reads a
    database and changes nothing in it.
    """
    produced = produced_by(built.assistant, args.facts, url, args.rerank)
    del produced["facts_sha256"], produced["reranker_sha256"]  # recorded as inputs
    if hashes is not None:
        produced |= hashes()
    name = db.database_name(url)
    return provenance.record(
        out,
        models=provenance.model_digests([args.model], args.base_url),
        inputs=inputs | {"facts": args.facts} | ({"reranker": args.rerank} if args.rerank else {}),
        rows_already=rows_already,
        settings=built.assistant.settings()
        # The app's search: keyword search over the database's documents, reranked.
        | {"retriever": "keyword", "base_url": args.base_url}
        # A run on a database of its own names it and the one it was cloned from; a run
        # that changes nothing names the database it read.
        | (
            {"cloned_from": cloned_from, "run_database": name}
            if cloned_from
            else {"database": name}
        )
        | produced
        | settings,
        base_url=args.base_url,
        more_environment={"postgresql": server_version(url)},
    )


def server_version(url: str) -> str:
    """The version of the PostgreSQL server holding the run's database."""
    engine = db.make_engine(url)
    try:
        with engine.connect() as connection:
            return str(connection.exec_driver_sql("show server_version").scalar())
    finally:
        engine.dispose()
