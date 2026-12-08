"""Application settings, loaded from environment variables and the project's .env file.

Every setting has one source of truth: the environment. Locally that is the .env file
(the same file docker-compose.yml reads), so the app and the containers always agree on
ports and passwords. In a deployed environment the variables are set directly and no
.env file is needed.

Variable names match .env exactly (case-insensitive): POSTGRES_PORT -> postgres_port.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/enterprise_rag/core/config.py -> project root is three levels above this package.
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds variables only Docker uses (e.g. ATTU_PORT)
    )

    # Hosts default to 127.0.0.1, not "localhost": on Windows "localhost" resolves to IPv6 ::1
    # first, our ports listen on IPv4 only, and each refused ::1 attempt costs ~2 seconds.

    # --- Postgres (database) ---
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5435
    postgres_db: str = "enterprise_rag"
    postgres_user: str = "rag"
    postgres_password: SecretStr

    # --- MinIO / S3 (object storage) ---
    minio_host: str = "127.0.0.1"
    minio_api_port: int = 9010
    minio_secure: bool = False  # True when the endpoint uses HTTPS
    minio_region: str = "us-east-1"
    minio_root_user: str
    minio_root_password: SecretStr
    minio_bucket_raw: str = "rag-raw"
    minio_bucket_parsed: str = "rag-parsed"

    # --- Milvus (vector database) ---
    milvus_host: str = "127.0.0.1"
    milvus_port: int = 19530
    milvus_token: SecretStr | None = None  # set when Milvus authentication is enabled
    milvus_db_name: str = "default"

    @property
    def postgres_url(self) -> str:
        """SQLAlchemy URL using the psycopg (v3) driver."""
        return (
            f"postgresql+psycopg://{self.postgres_user}:"
            f"{self.postgres_password.get_secret_value()}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def minio_endpoint(self) -> str:
        scheme = "https" if self.minio_secure else "http"
        return f"{scheme}://{self.minio_host}:{self.minio_api_port}"

    @property
    def milvus_uri(self) -> str:
        return f"http://{self.milvus_host}:{self.milvus_port}"


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them (environment is read on first call)."""
    return Settings()
