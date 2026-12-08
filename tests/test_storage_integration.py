"""Integration tests against the real Docker services.

Run with: uv run pytest -m integration   (needs: docker compose up -d)
"""

import uuid

import pytest

from enterprise_rag.core.config import get_settings
from enterprise_rag.storage.db import check_postgres, session_scope
from enterprise_rag.storage.object_store import get_object_store
from enterprise_rag.storage.vector_store import check_milvus

pytestmark = pytest.mark.integration


def test_postgres_connects():
    info = check_postgres()
    assert info["database"] == get_settings().postgres_db


def test_session_rolls_back_on_error():
    from sqlalchemy import text

    with pytest.raises(RuntimeError), session_scope() as session:
        session.execute(text("select 1"))
        raise RuntimeError("boom")


def test_object_store_round_trip():
    store = get_object_store()
    bucket = get_settings().minio_bucket_raw
    key = f"_tests/{uuid.uuid4()}.txt"
    try:
        store.put_bytes(bucket, key, b"hello", "text/plain")
        assert store.exists(bucket, key)
        assert store.get_bytes(bucket, key) == b"hello"
        assert key in store.list_keys(bucket, prefix="_tests/")
    finally:
        store.delete(bucket, key)
    assert not store.exists(bucket, key)


def test_milvus_connects():
    info = check_milvus()
    assert info["version"]
