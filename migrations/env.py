"""How Alembic reaches the database and what it compares the schemas with.

The URL comes, first found, from the caller (`chihozhwagroup.db.migrate` puts it in the
config's attributes), from `alembic -x url=...`, or from `CHIHOZHWA_DATABASE_URL`.
Only the project's own schemas are looked at; the version table is in `public`.
"""

from alembic import context
from sqlalchemy import create_engine, pool

# The app's tables join the same metadata when their module is imported.
import chihozhwagroup.appstore  # noqa: F401
from chihozhwagroup import config as settings
from chihozhwagroup import db

OWN_SCHEMAS = {"world", "kb", "app"}
target_metadata = db.metadata


def url() -> str:
    given = context.config.attributes.get("url") or context.get_x_argument(as_dictionary=True).get(
        "url"
    )
    return given or settings.database_url()


def include_name(name, type_, parent_names) -> bool:
    if type_ == "schema":
        return name in OWN_SCHEMAS
    return True


def run_offline() -> None:
    context.configure(
        url=url(),
        target_metadata=target_metadata,
        literal_binds=True,
        include_schemas=True,
        include_name=include_name,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_online() -> None:
    engine = create_engine(url(), poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                include_schemas=True,
                include_name=include_name,
                compare_type=True,
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_offline()
else:
    run_online()
