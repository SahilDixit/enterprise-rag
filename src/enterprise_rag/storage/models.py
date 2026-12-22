"""Postgres schema (v2) as SQLAlchemy 2.x typed models.

Postgres is the source of truth. MinIO holds file bytes (raw_key / parsed_key point to them),
Milvus holds vectors keyed by the same chunk_id. Only keys cross between the three systems.

Tables
    ingestion_runs     one row per pipeline run
    documents          one row per logical file (identity + who may see it)
    document_versions  one row per version of a file; also the work queue
    chunks             searchable pieces of one version (ACL copied for vector-side filtering)
    vector_outbox      changes Milvus must apply, written in the same transaction

Decisions (2026-12-23)
    1. Content that goes back to an older state is a NEW version (content_hash is indexed,
       not unique), so history stays linear.
    2. vector_outbox exists now; its relay worker comes in M2.
    3. Postgres is the job queue: workers claim document_versions rows with
       SELECT ... FOR UPDATE SKIP LOCKED (see ix_document_versions_queue).
    4. Direct uploads use source_uri = "upload://<org_id>/<filename>", so re-uploading the
       same name in the same org creates a new version of the same document.

Statuses are plain text + CHECK constraints (not Postgres ENUM types): adding a value later
is a one-line constraint change instead of an ALTER TYPE.
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    MetaData,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy import (
    text as sql_text,
)
from sqlalchemy.dialects.postgresql import ARRAY, CHAR, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Every constraint and index gets a predictable name, so later migrations can refer to them
# (Alembic cannot drop a constraint whose name Postgres made up).
NAMING_CONVENTION = {
    "pk": "pk_%(table_name)s",
    "fk": "fk_%(table_name)s_%(column_0_N_name)s_%(referred_table_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


# ----------------------------------------------------------------------------- value sets


class Visibility(StrEnum):
    PRIVATE = "private"  # owner (and allowed_groups) only
    ORG = "org"  # anyone in the org
    PUBLIC = "public"


class VersionStatus(StrEnum):
    RECEIVED = "RECEIVED"
    PARSING = "PARSING"
    PARSED = "PARSED"
    CHUNKING = "CHUNKING"
    CHUNKED = "CHUNKED"
    EMBEDDING = "EMBEDDING"
    INDEXED = "INDEXED"  # terminal: searchable
    FAILED = "FAILED"  # terminal: retries exhausted


TERMINAL_STATUSES = (VersionStatus.INDEXED, VersionStatus.FAILED)


class RunStatus(StrEnum):
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    PARTIAL = "PARTIAL"  # finished, some files failed
    FAILED = "FAILED"


class OutboxOp(StrEnum):
    UPSERT = "UPSERT"  # write this version's vectors
    DEACTIVATE = "DEACTIVATE"  # old version no longer searchable
    DELETE = "DELETE"  # remove the document's vectors
    ACL_UPDATE = "ACL_UPDATE"  # rewrite copied ACL fields on the vectors


def _in(column: str, values: type[StrEnum]) -> str:
    """SQL for: column IN ('A', 'B', ...), built from a StrEnum."""
    return f"{column} IN ({', '.join(repr(v.value) for v in values)})"


# Column helpers shared by several tables
def _created_at() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now())


def _updated_at() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


def _text_array() -> Mapped[list[str]]:
    return mapped_column(ARRAY(Text), server_default=sql_text("'{}'"))


# ----------------------------------------------------------------------------- tables


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"
    __table_args__ = (
        CheckConstraint(_in("status", RunStatus), name="status"),
        CheckConstraint(
            "files_seen >= 0 AND ingested >= 0 AND skipped >= 0 AND failed >= 0",
            name="counters_non_negative",
        ),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=sql_text("uuidv7()")
    )
    status: Mapped[str] = mapped_column(Text, server_default=RunStatus.RUNNING.value)
    triggered_by: Mapped[str] = mapped_column(Text)  # "cli:sahil", "schedule", "api:<user>"
    started_at: Mapped[datetime] = _created_at()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    files_seen: Mapped[int] = mapped_column(Integer, server_default="0")
    ingested: Mapped[int] = mapped_column(Integer, server_default="0")
    skipped: Mapped[int] = mapped_column(Integer, server_default="0")
    failed: Mapped[int] = mapped_column(Integer, server_default="0")
    report: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=sql_text("'{}'::jsonb"))

    versions: Mapped[list["DocumentVersion"]] = relationship(back_populates="run")


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        # (doc_id, org_id) is unique so chunks can point at both: a chunk can never carry an
        # org_id different from its document's.
        UniqueConstraint("doc_id", "org_id"),
        CheckConstraint(_in("visibility", Visibility), name="visibility"),
        CheckConstraint("acl_version >= 1", name="acl_version_positive"),
        # Points at the live version. Circular with document_versions, so it is added after
        # both tables exist (use_alter) and checked at COMMIT (deferrable), letting one
        # transaction insert a document and its first version in either order.
        ForeignKeyConstraint(
            ["doc_id", "current_version"],
            ["document_versions.doc_id", "document_versions.version"],
            name="fk_documents_current_version",
            use_alter=True,
            deferrable=True,
            initially="DEFERRED",
        ),
        # One live document per source location; soft-deleted rows do not block a re-ingest.
        Index(
            "uq_documents_live_source",
            "org_id",
            "source_system",
            "source_uri",
            unique=True,
            postgresql_where=sql_text("deleted_at IS NULL"),
        ),
    )

    doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=sql_text("uuidv7()")
    )
    org_id: Mapped[str] = mapped_column(Text)
    source_system: Mapped[str] = mapped_column(Text)  # "upload", "sharepoint", "s3", ...
    source_uri: Mapped[str] = mapped_column(Text)  # uploads: "upload://<org_id>/<filename>"
    filename: Mapped[str] = mapped_column(Text)
    mime_type: Mapped[str | None] = mapped_column(Text)
    current_version: Mapped[int | None] = mapped_column(Integer)  # NULL until first INDEXED

    visibility: Mapped[str] = mapped_column(Text, server_default=Visibility.ORG.value)
    owner_id: Mapped[str | None] = mapped_column(Text)
    allowed_groups: Mapped[list[str]] = _text_array()
    acl_version: Mapped[int] = mapped_column(Integer, server_default="1")  # bump on ACL change

    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = _updated_at()
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # soft delete

    versions: Mapped[list["DocumentVersion"]] = relationship(
        back_populates="document",
        foreign_keys="DocumentVersion.doc_id",
        order_by="DocumentVersion.version",
        passive_deletes=True,  # let ON DELETE CASCADE in Postgres do the work
    )


class DocumentVersion(Base):
    __tablename__ = "document_versions"
    __table_args__ = (
        CheckConstraint("version >= 1", name="version_positive"),
        CheckConstraint("size_bytes >= 0", name="size_non_negative"),
        CheckConstraint("attempts >= 0", name="attempts_non_negative"),
        CheckConstraint(_in("status", VersionStatus), name="status"),
        # A FAILED row must say why and where.
        CheckConstraint(
            "status <> 'FAILED' OR (error IS NOT NULL AND stage_failed IS NOT NULL)",
            name="failed_has_reason",
        ),
        # Work queue: only unfinished rows, ordered by when they may next be tried.
        # Workers: ... WHERE status NOT IN ('INDEXED','FAILED') AND next_attempt_at <= now()
        #          ORDER BY next_attempt_at LIMIT n FOR UPDATE SKIP LOCKED
        Index(
            "ix_document_versions_queue",
            "next_attempt_at",
            postgresql_where=sql_text("status NOT IN ('INDEXED', 'FAILED')"),
        ),
    )

    doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("documents.doc_id", ondelete="CASCADE"), primary_key=True
    )
    version: Mapped[int] = mapped_column(Integer, primary_key=True)

    content_hash: Mapped[str] = mapped_column(CHAR(64), index=True)  # SHA-256 hex; not unique
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    page_count: Mapped[int | None] = mapped_column(Integer)
    raw_key: Mapped[str] = mapped_column(Text)  # MinIO key in rag-raw
    parsed_key: Mapped[str | None] = mapped_column(Text)  # MinIO key in rag-parsed

    status: Mapped[str] = mapped_column(Text, server_default=VersionStatus.RECEIVED.value)
    error: Mapped[str | None] = mapped_column(Text)
    stage_failed: Mapped[str | None] = mapped_column(Text)

    # Lineage: which tool + version produced each stage, e.g. "pymupdf@1.26"
    parser: Mapped[str | None] = mapped_column(Text)
    cleaner: Mapped[str | None] = mapped_column(Text)
    chunker: Mapped[str | None] = mapped_column(Text)
    embedder: Mapped[str | None] = mapped_column(Text)

    # Queue bookkeeping
    attempts: Mapped[int] = mapped_column(Integer, server_default="0")
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    locked_by: Mapped[str | None] = mapped_column(Text)  # worker id holding the lease
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID, ForeignKey("ingestion_runs.run_id", ondelete="SET NULL"), index=True
    )
    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = _updated_at()

    document: Mapped[Document] = relationship(back_populates="versions", foreign_keys=[doc_id])
    run: Mapped[IngestionRun | None] = relationship(back_populates="versions")
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="version", order_by="Chunk.chunk_index", passive_deletes=True
    )


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        ForeignKeyConstraint(
            ["doc_id", "doc_version"],
            ["document_versions.doc_id", "document_versions.version"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["doc_id", "org_id"], ["documents.doc_id", "documents.org_id"], ondelete="CASCADE"
        ),
        # Also serves as the index for the (doc_id, doc_version) foreign key (leftmost prefix).
        UniqueConstraint("doc_id", "doc_version", "chunk_index"),
        CheckConstraint("chunk_index >= 0", name="chunk_index_non_negative"),
        CheckConstraint("token_count > 0", name="token_count_positive"),
        CheckConstraint("page_end >= page_start", name="page_range"),
        CheckConstraint(_in("visibility", Visibility), name="visibility"),
        # Keyword search / listing only ever touches searchable chunks.
        Index("ix_chunks_active_org", "org_id", postgresql_where=sql_text("is_active")),
    )

    chunk_id: Mapped[str] = mapped_column(Text, primary_key=True)  # "<doc_id>:v<version>:<index>"
    doc_id: Mapped[uuid.UUID] = mapped_column(UUID)
    doc_version: Mapped[int] = mapped_column(Integer)
    org_id: Mapped[str] = mapped_column(Text)

    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)  # shown to the LLM and the user
    text_for_embedding: Mapped[str] = mapped_column(Text)  # text + context (title, section path)
    token_count: Mapped[int] = mapped_column(Integer)
    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)
    section_path: Mapped[list[str]] = _text_array()  # ["Leave policy", "Sick leave"]
    element_types: Mapped[list[str]] = _text_array()  # ["paragraph", "table"]

    # ACL copied from the document on purpose (denormalized) so Milvus can filter during the
    # vector search. acl_version tells a stale copy from a current one.
    visibility: Mapped[str] = mapped_column(Text)
    owner_id: Mapped[str | None] = mapped_column(Text)
    allowed_groups: Mapped[list[str]] = _text_array()
    acl_version: Mapped[int] = mapped_column(Integer)

    is_active: Mapped[bool] = mapped_column(server_default=sql_text("false"))
    created_at: Mapped[datetime] = _created_at()

    version: Mapped[DocumentVersion] = relationship(back_populates="chunks")

    @staticmethod
    def make_id(doc_id: uuid.UUID, version: int, index: int) -> str:
        """Deterministic id: a retry produces the same id, so writes are idempotent upserts."""
        return f"{doc_id}:v{version}:{index}"


class VectorOutbox(Base):
    """Changes Milvus must apply, written in the same transaction as the Postgres change.

    No foreign key to documents on purpose: a DELETE event must outlive the document row.
    """

    __tablename__ = "vector_outbox"
    __table_args__ = (
        CheckConstraint(_in("op", OutboxOp), name="op"),
        CheckConstraint("attempts >= 0", name="attempts_non_negative"),
        # The relay only scans unprocessed rows, oldest first.
        Index(
            "ix_vector_outbox_pending",
            "outbox_id",
            postgresql_where=sql_text("processed_at IS NULL"),
        ),
    )

    outbox_id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    doc_id: Mapped[uuid.UUID] = mapped_column(UUID)
    doc_version: Mapped[int | None] = mapped_column(Integer)  # NULL for whole-document ops
    op: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=sql_text("'{}'::jsonb"))
    created_at: Mapped[datetime] = _created_at()
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attempts: Mapped[int] = mapped_column(Integer, server_default="0")
    last_error: Mapped[str | None] = mapped_column(Text)
