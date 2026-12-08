"""Milvus connection.

Only the connection lives here for now. The chunks collection (schema, HNSW index, upsert
and search) is added in the search milestone, once chunks and embeddings exist.
"""

from functools import lru_cache

from pymilvus import MilvusClient

from enterprise_rag.core.config import get_settings


@lru_cache
def get_milvus_client() -> MilvusClient:
    s = get_settings()
    token = s.milvus_token.get_secret_value() if s.milvus_token else ""
    return MilvusClient(uri=s.milvus_uri, token=token, db_name=s.milvus_db_name, timeout=10)


def check_milvus() -> dict[str, str]:
    """Report server version and existing collections."""
    client = get_milvus_client()
    collections = client.list_collections()
    return {
        "uri": get_settings().milvus_uri,
        "version": client.get_server_version(),
        "collections": ", ".join(collections) if collections else "(none yet)",
    }
