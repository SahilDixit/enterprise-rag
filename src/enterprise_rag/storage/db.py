"""Postgres access: one shared engine (connection pool) and short-lived sessions."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from enterprise_rag.core.config import get_settings


@lru_cache
def get_engine() -> Engine:
    """The engine owns a pool of connections; create it once per process."""
    return create_engine(
        get_settings().postgres_url,
        pool_size=5,  # connections kept open
        max_overflow=5,  # extra connections allowed under load
        pool_pre_ping=True,  # test a pooled connection before use (survives DB restarts)
    )


@lru_cache
def _session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    """One unit of work: commit if the block succeeds, roll back if it raises.

    with session_scope() as session:
        session.add(...)
    """
    session = _session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_postgres() -> dict[str, str]:
    """Connect and report server version, database and user."""
    with get_engine().connect() as conn:
        row = conn.execute(
            text("select split_part(version(), ' on ', 1), current_database(), current_user")
        ).one()
    return {"version": row[0], "database": row[1], "user": row[2]}
