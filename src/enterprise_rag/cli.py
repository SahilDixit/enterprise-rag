"""Command-line entry point: `uv run enterprise-rag <command>`."""

import argparse
import sys
import time
from collections.abc import Callable

from enterprise_rag.storage.db import check_postgres
from enterprise_rag.storage.object_store import check_object_store
from enterprise_rag.storage.vector_store import check_milvus

CHECKS: dict[str, Callable[[], dict[str, str]]] = {
    "Postgres (database)": check_postgres,
    "MinIO (object storage)": check_object_store,
    "Milvus (vector database)": check_milvus,
}


def run_checks() -> int:
    """Check every service; return 0 if all pass, 1 otherwise."""
    failed = 0
    for name, check in CHECKS.items():
        start = time.perf_counter()
        try:
            details = check()
        except Exception as err:  # report any failure and keep checking the others
            failed += 1
            print(f"FAIL  {name}: {type(err).__name__}: {err}")
            continue
        ms = (time.perf_counter() - start) * 1000
        print(f"OK    {name}  ({ms:.0f} ms)")
        for key, value in details.items():
            print(f"        {key}: {value}")
    print()
    print("All services reachable." if not failed else f"{failed} service(s) failed.")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="enterprise-rag")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="check connections to Postgres, MinIO and Milvus")
    args = parser.parse_args()

    if args.command == "check":
        sys.exit(run_checks())
