"""Object storage behind a small interface.

The rest of the code depends on the ObjectStore protocol, not on MinIO. S3ObjectStore speaks
the standard S3 API, so the same class works with MinIO, AWS S3, SeaweedFS or Garage:
switching is a configuration change.
"""

from functools import lru_cache
from typing import Protocol

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from enterprise_rag.core.config import get_settings


class ObjectStore(Protocol):
    def put_bytes(
        self, bucket: str, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None: ...
    def get_bytes(self, bucket: str, key: str) -> bytes: ...
    def exists(self, bucket: str, key: str) -> bool: ...
    def delete(self, bucket: str, key: str) -> None: ...
    def list_keys(self, bucket: str, prefix: str = "") -> list[str]: ...


class S3ObjectStore:
    def __init__(
        self, endpoint_url: str, access_key: str, secret_key: str, region: str = "us-east-1"
    ) -> None:
        self._s3 = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},  # MinIO uses http://host/bucket/key URLs
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )

    def put_bytes(
        self, bucket: str, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None:
        self._s3.put_object(Bucket=bucket, Key=key, Body=data, ContentType=content_type)

    def get_bytes(self, bucket: str, key: str) -> bytes:
        return self._s3.get_object(Bucket=bucket, Key=key)["Body"].read()

    def exists(self, bucket: str, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=bucket, Key=key)
            return True
        except ClientError as err:
            if err.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def delete(self, bucket: str, key: str) -> None:
        self._s3.delete_object(Bucket=bucket, Key=key)

    def list_keys(self, bucket: str, prefix: str = "") -> list[str]:
        keys: list[str] = []
        for page in self._s3.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=prefix
        ):
            keys.extend(obj["Key"] for obj in page.get("Contents", []))
        return keys

    def bucket_names(self) -> list[str]:
        return [b["Name"] for b in self._s3.list_buckets().get("Buckets", [])]


@lru_cache
def get_object_store() -> S3ObjectStore:
    s = get_settings()
    return S3ObjectStore(
        endpoint_url=s.minio_endpoint,
        access_key=s.minio_root_user,
        secret_key=s.minio_root_password.get_secret_value(),
        region=s.minio_region,
    )


def check_object_store() -> dict[str, str]:
    """List buckets and do a write → read → delete round trip in the raw bucket."""
    s = get_settings()
    store = get_object_store()
    buckets = store.bucket_names()
    missing = [b for b in (s.minio_bucket_raw, s.minio_bucket_parsed) if b not in buckets]
    if missing:
        raise RuntimeError(f"missing buckets: {', '.join(missing)}")

    key = "_healthcheck/probe.txt"
    payload = b"ok"
    store.put_bytes(s.minio_bucket_raw, key, payload, "text/plain")
    try:
        if store.get_bytes(s.minio_bucket_raw, key) != payload:
            raise RuntimeError("read back different bytes than written")
    finally:
        store.delete(s.minio_bucket_raw, key)
    return {"endpoint": s.minio_endpoint, "buckets": ", ".join(sorted(buckets)), "round_trip": "ok"}
