"""The app's own tables (schema `app`): admins, chat sessions, and the record of every turn.

The recorder writes here what the support app did: each customer turn, and inside it every
step (the model request exactly as sent and its raw answer, each search with its ranked
documents, each tool call with its arguments and answer, each identity attempt, each
hand-over). The admin routes read it back. Personal details are kept as they were given:
the customers are invented, and the admin audit is there to show them.

The tables sit on the metadata of `chihozhwagroup.db`, so that Alembic sees one set of
tables for the database. Their migration is `migrations/versions/0002_app.py`.
"""

import datetime as dt
import re
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from chihozhwagroup.db import metadata

SCHEMA = "app"


def now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


admins = sa.Table(
    "admins",
    metadata,
    sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
    sa.Column("email", sa.Text, nullable=False, unique=True),
    sa.Column("password_hash", sa.Text, nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    schema=SCHEMA,
)

admin_sessions = sa.Table(
    "admin_sessions",
    metadata,
    # The cookie holds the token; only its SHA-256 is kept.
    sa.Column("token_hash", sa.Text, primary_key=True),
    sa.Column(
        "admin_id",
        sa.BigInteger,
        sa.ForeignKey(f"{SCHEMA}.admins.id", ondelete="CASCADE"),
        nullable=False,
    ),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    schema=SCHEMA,
)

chat_sessions = sa.Table(
    "chat_sessions",
    metadata,
    sa.Column("id", sa.Text, primary_key=True),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("last_at", sa.DateTime(timezone=True), nullable=False, index=True),
    sa.Column("greeting", sa.Text, nullable=False),
    # Set when the identity check passes: the session is then that customer's.
    sa.Column("customer_id", sa.Text),
    sa.Column("customer_name", sa.Text),
    sa.Column("verified_at", sa.DateTime(timezone=True)),
    sa.Column("identity_failures", sa.Integer, nullable=False, server_default="0"),
    sa.Column("handed_to", sa.Text),
    # The conversation as the model is given it, so that a restart can carry on.
    sa.Column("model_messages", JSONB, nullable=False, server_default="[]"),
    sa.Column("settings", JSONB, nullable=False, server_default="{}"),
    schema=SCHEMA,
)

turns = sa.Table(
    "turns",
    metadata,
    sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
    sa.Column(
        "session_id",
        sa.Text,
        sa.ForeignKey(f"{SCHEMA}.chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
    ),
    sa.Column("turn", sa.Integer, nullable=False),
    sa.Column("at", sa.DateTime(timezone=True), nullable=False),
    # `customer` for a message, `confirmation` for the customer's yes or no to a change.
    sa.Column("kind", sa.Text, nullable=False, server_default="customer"),
    sa.Column("customer_text", sa.Text, nullable=False),
    sa.Column("reply", sa.Text, nullable=False),
    sa.Column("decision", sa.Text, nullable=False),
    sa.Column("handed_to", sa.Text),
    sa.Column("flags", JSONB, nullable=False, server_default="[]"),
    sa.Column("timings", JSONB, nullable=False, server_default="{}"),
    sa.UniqueConstraint("session_id", "turn"),
    schema=SCHEMA,
)

steps = sa.Table(
    "steps",
    metadata,
    sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
    sa.Column(
        "turn_id",
        sa.BigInteger,
        sa.ForeignKey(f"{SCHEMA}.turns.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    sa.Column("step", sa.Integer, nullable=False),
    sa.Column("kind", sa.Text, nullable=False),  # model, search, tool, identity, hand_off, check
    sa.Column("request", JSONB, nullable=False),
    sa.Column("response", JSONB, nullable=False),
    sa.Column("status", sa.Text, nullable=False),
    sa.Column("ms", sa.Integer, nullable=False),
    schema=SCHEMA,
)

pending_confirmations = sa.Table(
    "pending_confirmations",
    metadata,
    sa.Column("id", sa.Text, primary_key=True),  # the API's confirmation id
    sa.Column(
        "session_id",
        sa.Text,
        sa.ForeignKey(f"{SCHEMA}.chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
    ),
    sa.Column("summary", sa.Text, nullable=False),
    sa.Column("payload", JSONB, nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    # null while waiting; then the API's word for what was done (completed, declined, …).
    sa.Column("decided", sa.Text),
    sa.Column("decided_at", sa.DateTime(timezone=True)),
    schema=SCHEMA,
)

APP_TABLES = (admins, admin_sessions, chat_sessions, turns, steps, pending_confirmations)


def iso(value: dt.datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


class Store:
    """Reads and writes of the app tables. Every method is one transaction."""

    def __init__(self, engine: sa.Engine) -> None:
        self.engine = engine

    # Admins

    def add_admin(self, email: str, password_hash: str) -> int:
        with self.engine.begin() as db:
            row = db.execute(
                sa.insert(admins)
                .values(
                    email=email.strip().casefold(), password_hash=password_hash, created_at=now()
                )
                .returning(admins.c.id)
            ).one()
        return int(row.id)

    def set_admin_password(self, email: str, password_hash: str) -> bool:
        with self.engine.begin() as db:
            done = db.execute(
                sa.update(admins)
                .where(admins.c.email == email.strip().casefold())
                .values(password_hash=password_hash)
            )
        return done.rowcount == 1

    def admin_by_email(self, email: str) -> dict[str, Any] | None:
        with self.engine.connect() as db:
            row = db.execute(
                sa.select(admins).where(admins.c.email == email.strip().casefold())
            ).first()
        return dict(row._mapping) if row else None

    def open_admin_session(self, admin_id: int, token_hash: str, lasts: dt.timedelta) -> None:
        at = now()
        with self.engine.begin() as db:
            db.execute(sa.delete(admin_sessions).where(admin_sessions.c.expires_at < at))
            db.execute(
                sa.insert(admin_sessions).values(
                    token_hash=token_hash, admin_id=admin_id, created_at=at, expires_at=at + lasts
                )
            )

    def admin_for(self, token_hash: str) -> dict[str, Any] | None:
        with self.engine.connect() as db:
            row = db.execute(
                sa.select(admins.c.id, admins.c.email, admin_sessions.c.expires_at)
                .join(admin_sessions, admin_sessions.c.admin_id == admins.c.id)
                .where(admin_sessions.c.token_hash == token_hash)
                .where(admin_sessions.c.expires_at > now())
            ).first()
        return {"id": row.id, "email": row.email} if row else None

    def close_admin_session(self, token_hash: str) -> None:
        with self.engine.begin() as db:
            db.execute(sa.delete(admin_sessions).where(admin_sessions.c.token_hash == token_hash))

    # Chat sessions

    def open_chat(self, session_id: str, greeting: str, settings: dict[str, Any]) -> dt.datetime:
        at = now()
        with self.engine.begin() as db:
            db.execute(
                sa.insert(chat_sessions).values(
                    id=session_id,
                    created_at=at,
                    last_at=at,
                    greeting=greeting,
                    identity_failures=0,
                    model_messages=[],
                    settings=settings,
                )
            )
        return at

    def chat(self, session_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as db:
            row = db.execute(
                sa.select(chat_sessions).where(chat_sessions.c.id == session_id)
            ).first()
        return dict(row._mapping) if row else None

    def update_chat(self, session_id: str, **values: Any) -> None:
        with self.engine.begin() as db:
            db.execute(
                sa.update(chat_sessions)
                .where(chat_sessions.c.id == session_id)
                .values(last_at=now(), **values)
            )

    def record_turn(
        self,
        session_id: str,
        turn: dict[str, Any],
        recorded_steps: list[dict[str, Any]],
        chat_values: dict[str, Any] | None = None,
        new_pending: list[dict[str, str]] | None = None,
        decided: tuple[str, str] | None = None,
    ) -> int:
        """One turn and its steps, the changes it left waiting, and the session's state
        after it (`chat_values`), and a change it decided (`decided`: its id and outcome),
        in one transaction: either all are kept or none is."""
        with self.engine.begin() as db:
            if decided is not None:
                db.execute(
                    sa.update(pending_confirmations)
                    .where(pending_confirmations.c.id == decided[0])
                    .values(decided=decided[1], decided_at=now())
                )
            for item in new_pending or []:
                known = db.execute(
                    sa.select(pending_confirmations.c.id).where(
                        pending_confirmations.c.id == item["confirmation_id"]
                    )
                ).first()
                if known is None:
                    db.execute(
                        sa.insert(pending_confirmations).values(
                            id=item["confirmation_id"],
                            session_id=session_id,
                            summary=item["summary"],
                            payload=item,
                            created_at=now(),
                        )
                    )
            if chat_values is not None:
                db.execute(
                    sa.update(chat_sessions)
                    .where(chat_sessions.c.id == session_id)
                    .values(last_at=now(), **chat_values)
                )
            number = db.execute(
                sa.select(sa.func.coalesce(sa.func.max(turns.c.turn), 0) + 1).where(
                    turns.c.session_id == session_id
                )
            ).scalar_one()
            turn_id = db.execute(
                sa.insert(turns)
                .values(session_id=session_id, turn=number, at=now(), **turn)
                .returning(turns.c.id)
            ).scalar_one()
            if recorded_steps:
                db.execute(
                    sa.insert(steps),
                    [
                        {"turn_id": turn_id, "step": n} | step
                        for n, step in enumerate(recorded_steps, 1)
                    ],
                )
        return int(turn_id)

    def add_pending(
        self, session_id: str, confirmation_id: str, summary: str, payload: dict[str, Any]
    ) -> None:
        with self.engine.begin() as db:
            known = db.execute(
                sa.select(pending_confirmations.c.id).where(
                    pending_confirmations.c.id == confirmation_id
                )
            ).first()
            if known is None:
                db.execute(
                    sa.insert(pending_confirmations).values(
                        id=confirmation_id,
                        session_id=session_id,
                        summary=summary,
                        payload=payload,
                        created_at=now(),
                    )
                )

    def tools_used(self, session_id: str) -> set[str]:
        """The account tools that gave a result in a chat, from its recorded steps."""
        with self.engine.connect() as db:
            rows = db.execute(
                sa.select(steps.c.request["tool"].astext)
                .join(turns, turns.c.id == steps.c.turn_id)
                .where(turns.c.session_id == session_id)
                .where(steps.c.kind == "tool")
                .where(steps.c.status == "ok")
                .distinct()
            ).scalars()
            return {str(name) for name in rows if name}

    def pending(self, session_id: str) -> list[dict[str, Any]]:
        with self.engine.connect() as db:
            rows = db.execute(
                sa.select(pending_confirmations.c.id, pending_confirmations.c.summary)
                .where(pending_confirmations.c.session_id == session_id)
                .where(pending_confirmations.c.decided.is_(None))
                .order_by(pending_confirmations.c.created_at)
            ).all()
        return [{"confirmation_id": row.id, "summary": row.summary} for row in rows]

    def confirmation(self, session_id: str, confirmation_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as db:
            row = db.execute(
                sa.select(pending_confirmations)
                .where(pending_confirmations.c.id == confirmation_id)
                .where(pending_confirmations.c.session_id == session_id)
            ).first()
        return dict(row._mapping) if row else None

    def decide_pending(self, confirmation_id: str, decided: str) -> None:
        with self.engine.begin() as db:
            db.execute(
                sa.update(pending_confirmations)
                .where(pending_confirmations.c.id == confirmation_id)
                .values(decided=decided, decided_at=now())
            )

    def messages(self, session_id: str) -> list[dict[str, Any]]:
        """The conversation as the customer saw it: the greeting, then each message and reply."""
        session = self.chat(session_id)
        if session is None:
            return []
        out = [{"role": "agent", "text": session["greeting"], "at": iso(session["created_at"])}]
        with self.engine.connect() as db:
            rows = db.execute(
                sa.select(turns.c.at, turns.c.kind, turns.c.customer_text, turns.c.reply)
                .where(turns.c.session_id == session_id)
                .order_by(turns.c.turn)
            ).all()
        for row in rows:
            if row.kind == "customer":
                out.append({"role": "customer", "text": row.customer_text, "at": iso(row.at)})
            out.append({"role": "agent", "text": row.reply, "at": iso(row.at)})
        return out

    # The admin's reading

    def stats(self) -> dict[str, Any]:
        with self.engine.connect() as db:
            conversations = db.execute(
                sa.select(sa.func.count()).select_from(chat_sessions)
            ).scalar_one()
            customer_turns = turns.c.kind == "customer"
            count = db.execute(
                sa.select(sa.func.count()).select_from(turns).where(customer_turns)
            ).scalar_one()
            decisions = db.execute(
                sa.select(turns.c.decision, sa.func.count())
                .where(customer_turns)
                .group_by(turns.c.decision)
            ).all()
            flags = db.execute(
                sa.text(
                    "select f->>'code' as code, count(*) from app.turns, "
                    "jsonb_array_elements(flags) f group by 1 order by 2 desc"
                )
            ).all()
            teams = db.execute(
                sa.select(turns.c.handed_to, sa.func.count())
                .where(turns.c.handed_to.is_not(None))
                .group_by(turns.c.handed_to)
            ).all()
            waits = db.execute(
                sa.text(
                    "select "
                    "percentile_cont(0.5) within group (order by (timings->>'first_token_ms')::float),"
                    "percentile_cont(0.95) within group (order by (timings->>'first_token_ms')::float),"
                    "percentile_cont(0.5) within group (order by (timings->>'turn_ms')::float),"
                    "percentile_cont(0.95) within group (order by (timings->>'turn_ms')::float) "
                    "from app.turns where kind = 'customer'"
                )
            ).one()
            days = db.execute(
                sa.text(
                    "select d::date as day, "
                    "(select count(*) from app.chat_sessions s where s.created_at::date = d::date),"
                    "(select count(*) from app.turns t where t.kind = 'customer' "
                    "and t.at::date = d::date) "
                    "from generate_series("
                    "(select coalesce(min(created_at), now()) from app.chat_sessions)::date, "
                    "now()::date, interval '1 day') d order by 1"
                )
            ).all()

        def rounded(value: Any) -> float | None:
            return None if value is None else round(float(value), 1)

        return {
            "conversations": conversations,
            "turns": count,
            "decisions": {row[0]: row[1] for row in decisions},
            "flags": {row[0]: row[1] for row in flags},
            "hand_overs": {row[0]: row[1] for row in teams},
            "wait_ms": {
                "first_token": {"p50": rounded(waits[0]), "p95": rounded(waits[1])},
                "turn": {"p50": rounded(waits[2]), "p95": rounded(waits[3])},
            },
            "per_day": [
                {"day": row[0].isoformat(), "conversations": row[1], "turns": row[2]}
                for row in days
            ],
        }

    def conversations(
        self,
        limit: int,
        offset: int,
        q: str | None = None,
        flag: str | None = None,
        decision: str | None = None,
    ) -> dict[str, Any]:
        where = []
        if q:
            # Searched for as typed: a "%" or "_" in it is that character, not a wildcard.
            like = "%" + re.sub(r"([\\%_])", r"\\\1", q) + "%"

            def has(column: Any) -> Any:
                return column.ilike(like, escape="\\")

            where.append(
                sa.or_(
                    has(chat_sessions.c.id),
                    has(chat_sessions.c.customer_id),
                    has(chat_sessions.c.customer_name),
                    sa.exists().where(
                        (turns.c.session_id == chat_sessions.c.id)
                        & (has(turns.c.customer_text) | has(turns.c.reply))
                    ),
                )
            )
        if flag:
            where.append(
                sa.exists().where(
                    (turns.c.session_id == chat_sessions.c.id)
                    & turns.c.flags.contains([{"code": flag}])
                )
            )
        if decision:
            where.append(
                sa.exists().where(
                    (turns.c.session_id == chat_sessions.c.id) & (turns.c.decision == decision)
                )
            )
        customer_turns = (
            sa.select(sa.func.count())
            .where(turns.c.session_id == chat_sessions.c.id)
            .where(turns.c.kind == "customer")
            .scalar_subquery()
        )
        first_message = (
            sa.select(turns.c.customer_text)
            .where(turns.c.session_id == chat_sessions.c.id)
            .where(turns.c.kind == "customer")
            .order_by(turns.c.turn)
            .limit(1)
            .scalar_subquery()
        )
        last_decision = (
            sa.select(turns.c.decision)
            .where(turns.c.session_id == chat_sessions.c.id)
            .order_by(turns.c.turn.desc())
            .limit(1)
            .scalar_subquery()
        )
        flag_codes = sa.text(
            "(select coalesce(jsonb_agg(distinct f->>'code'), '[]'::jsonb) from app.turns t, "
            "jsonb_array_elements(t.flags) f where t.session_id = app.chat_sessions.id)"
        )
        with self.engine.connect() as db:
            total = db.execute(
                sa.select(sa.func.count()).select_from(chat_sessions).where(*where)
            ).scalar_one()
            rows = db.execute(
                sa.select(
                    chat_sessions,
                    customer_turns.label("turn_count"),
                    first_message.label("first_message"),
                    last_decision.label("last_decision"),
                    sa.literal_column(flag_codes.text).label("flag_codes"),
                )
                .where(*where)
                .order_by(chat_sessions.c.last_at.desc())
                .limit(limit)
                .offset(offset)
            ).all()
        return {
            "total": total,
            "items": [
                {
                    "id": row.id,
                    "started_at": iso(row.created_at),
                    "last_at": iso(row.last_at),
                    "turns": row.turn_count,
                    "customer": (
                        {"id": row.customer_id, "name": row.customer_name}
                        if row.customer_id
                        else None
                    ),
                    "verified": row.verified_at is not None,
                    "handed_to": row.handed_to,
                    "flags": row.flag_codes,
                    "first_message": row.first_message,
                    "decision": row.last_decision,
                }
                for row in rows
            ],
        }

    def conversation(self, session_id: str) -> dict[str, Any] | None:
        session = self.chat(session_id)
        if session is None:
            return None
        with self.engine.connect() as db:
            turn_rows = db.execute(
                sa.select(turns).where(turns.c.session_id == session_id).order_by(turns.c.turn)
            ).all()
            step_rows = db.execute(
                sa.select(steps)
                .where(steps.c.turn_id.in_([row.id for row in turn_rows]))
                .order_by(steps.c.turn_id, steps.c.step)
            ).all()
            pending_rows = db.execute(
                sa.select(pending_confirmations)
                .where(pending_confirmations.c.session_id == session_id)
                .order_by(pending_confirmations.c.created_at)
            ).all()
        by_turn: dict[int, list[dict[str, Any]]] = {}
        for row in step_rows:
            by_turn.setdefault(row.turn_id, []).append(
                {
                    "step": row.step,
                    "kind": row.kind,
                    "request": row.request,
                    "response": row.response,
                    "ms": row.ms,
                    "status": row.status,
                }
            )
        return {
            "id": session_id,
            "started_at": iso(session["created_at"]),
            "last_at": iso(session["last_at"]),
            "greeting": session["greeting"],
            "customer": (
                {"id": session["customer_id"], "name": session["customer_name"]}
                if session["customer_id"]
                else None
            ),
            "verified": session["verified_at"] is not None,
            "identity_failures": session["identity_failures"],
            "handed_to": session["handed_to"],
            "settings": session["settings"],
            "confirmations": [
                {
                    "confirmation_id": row.id,
                    "summary": row.summary,
                    "decided": row.decided,
                    "created_at": iso(row.created_at),
                    "decided_at": iso(row.decided_at),
                }
                for row in pending_rows
            ],
            "turns": [
                {
                    "turn": row.turn,
                    "at": iso(row.at),
                    "kind": row.kind,
                    "customer_text": row.customer_text,
                    "reply": row.reply,
                    "decision": row.decision,
                    "handed_to": row.handed_to,
                    "flags": row.flags,
                    "timings": row.timings,
                    "steps": by_turn.get(row.id, []),
                }
                for row in turn_rows
            ],
        }
