"""Unit tests for settings. They ignore the real .env file so they behave the same everywhere."""

import pytest
from pydantic import ValidationError

from enterprise_rag.core.config import Settings

REQUIRED = {
    "POSTGRES_PASSWORD": "pg-secret",
    "MINIO_ROOT_USER": "admin",
    "MINIO_ROOT_PASSWORD": "minio-secret",
}


@pytest.fixture
def env(monkeypatch):
    for key, value in REQUIRED.items():
        monkeypatch.setenv(key, value)
    return monkeypatch


def test_defaults_and_derived_urls(env):
    s = Settings(_env_file=None)
    assert s.postgres_url == "postgresql+psycopg://rag:pg-secret@127.0.0.1:5435/enterprise_rag"
    assert s.minio_endpoint == "http://127.0.0.1:9010"
    assert s.milvus_uri == "http://127.0.0.1:19530"


def test_environment_overrides_defaults(env):
    env.setenv("POSTGRES_PORT", "6000")
    env.setenv("MINIO_SECURE", "true")
    s = Settings(_env_file=None)
    assert s.postgres_port == 6000
    assert s.minio_endpoint.startswith("https://")


def test_secrets_are_hidden_when_printed(env):
    s = Settings(_env_file=None)
    assert "pg-secret" not in repr(s)
    assert "minio-secret" not in str(s.minio_root_password)


def test_missing_password_is_an_error(monkeypatch):
    for key in REQUIRED:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
