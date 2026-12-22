"""Alembic environment: connects with our Settings and compares against our models."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine

from enterprise_rag.core.config import get_settings
from enterprise_rag.storage.models import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# What the schema SHOULD look like; autogenerate diffs the live database against this.
target_metadata = Base.metadata

COMPARE_OPTIONS = {
    "target_metadata": target_metadata,
    "compare_type": True,  # also detect column type changes
    "compare_server_default": True,  # and DEFAULT changes
}


def run_migrations_offline() -> None:
    """`alembic upgrade head --sql`: print the SQL instead of running it."""
    context.configure(
        url=get_settings().postgres_url,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        **COMPARE_OPTIONS,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Connect to Postgres and apply migrations, all in one transaction."""
    engine = create_engine(get_settings().postgres_url)
    with engine.connect() as connection:
        context.configure(connection=connection, **COMPARE_OPTIONS)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
