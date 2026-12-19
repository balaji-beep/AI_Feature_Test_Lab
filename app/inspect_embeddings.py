"""
QA inspection utility for embeddings stored in the project's ChromaDB database.

Reads data only — no new collections, no upserts, no FreeLLMAPI calls.

Run from the project root:

    python -m app.inspect_embeddings
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Any, Sequence

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

# Reuse the same persistent path and client factory as indexing (app/vector_store.py).
from app.vector_store import DB_PATH, get_client

# Separator line width for readable terminal output on macOS and Windows.
_LINE_WIDTH = 72


@dataclass
class ValidationSummary:
    """Counts every atomic validation check (per record and per collection)."""

    records_inspected: int = 0
    checks_passed: int = 0
    checks_failed: int = 0
    failure_messages: list[str] = field(default_factory=list)

    def record_pass(self, count: int = 1) -> None:
        self.checks_passed += count

    def record_fail(self, message: str) -> None:
        self.checks_failed += 1
        self.failure_messages.append(message)


def connect_to_chroma() -> ClientAPI:
    """
    Connect to the existing on-disk Chroma database.

    Raises RuntimeError with a clear message if the database folder is missing.
    """
    if not DB_PATH.exists():
        raise RuntimeError(
            f"Chroma database directory not found: {DB_PATH}\n"
            "Expected a 'chroma_db' folder at the project root. "
            "Build the index first with: python -m app.vector_store"
        )

    if not DB_PATH.is_dir():
        raise RuntimeError(
            f"Chroma database path exists but is not a directory: {DB_PATH}"
        )

    try:
        return get_client()
    except Exception as exc:
        raise RuntimeError(
            f"Could not connect to ChromaDB at {DB_PATH}. "
            f"Details: {exc}"
        ) from exc


def list_all_collections(client: ClientAPI) -> list[str]:
    """Return collection names currently stored in the database."""
    try:
        collections = client.list_collections()
    except Exception as exc:
        raise RuntimeError(f"Failed to list Chroma collections: {exc}") from exc

    names: list[str] = []
    for item in collections:
        # Chroma 1.x returns collection objects with a .name attribute.
        if hasattr(item, "name"):
            names.append(str(item.name))
        else:
            names.append(str(item))
    return sorted(names)


def open_collection_read_only(client: ClientAPI, name: str) -> Collection:
    """
    Open a collection without an embedding function (vectors are already stored).

    Does not create collections — QA is inspecting what already exists.
    """
    return client.get_collection(name=name, embedding_function=None)


def fetch_all_records(collection: Collection) -> dict[str, list[Any]]:
    """
    Load every row with IDs, document text, metadata, and embedding vectors.
    """
    return collection.get(
        include=["embeddings", "documents", "metadatas"],
    )


def _payload_field_list(payload: dict[str, Any], key: str) -> list[Any]:
    """
    Extract a list field from a Chroma get() response.

    Avoids `value or []` because NumPy arrays break boolean checks.
    """
    value = payload.get(key)
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        return list(value)
    except TypeError:
        return [value]


def _embedding_as_sequence(raw: Any) -> Sequence[float] | None:
    """Normalize Chroma/Numpy embedding payloads into a simple sequence of numbers."""
    if raw is None:
        return None

    if hasattr(raw, "tolist"):
        # NumPy arrays are common when Chroma returns embeddings.
        raw = raw.tolist()

    if not isinstance(raw, (list, tuple)):
        return None

    return raw


def _format_preview(values: Sequence[float], count: int = 10) -> str:
    """Format the first N embedding components for terminal display."""
    preview = list(values[:count])
    formatted = ", ".join(f"{float(v):.6f}" for v in preview)
    return f"[{formatted}]"


def validate_embedding_vector(
    vector: Sequence[float],
    *,
    chunk_id: str,
    collection_name: str,
    summary: ValidationSummary,
) -> int | None:
    """
    Validate one embedding vector.

    Returns the vector dimension when valid, or None when a hard failure occurred.
    """
    label = f"{collection_name} / {chunk_id}"

    # Check: vector must not be empty.
    if len(vector) == 0:
        summary.record_fail(f"{label}: embedding vector is empty.")
        return None
    summary.record_pass()

    # Check: every value must be a finite number (no NaN or infinity).
    for index, value in enumerate(vector):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            summary.record_fail(
                f"{label}: non-numeric value at index {index} ({type(value).__name__})."
            )
            return None
        if not math.isfinite(float(value)):
            summary.record_fail(
                f"{label}: non-finite value at index {index}."
            )
            return None
    summary.record_pass()

    # Check: vector must not be all zeros.
    if all(float(v) == 0.0 for v in vector):
        summary.record_fail(f"{label}: embedding is entirely zeros.")
        return None
    summary.record_pass()

    return len(vector)


def validate_record_counts(
    ids: list[Any],
    documents: list[Any],
    embeddings: list[Any],
    *,
    collection_name: str,
    summary: ValidationSummary,
) -> None:
    """Check that parallel lists returned by Chroma have matching lengths."""
    n_ids = len(ids)
    n_docs = len(documents)
    n_embs = len(embeddings)

    if n_ids == n_docs == n_embs:
        summary.record_pass()
    else:
        summary.record_fail(
            f"{collection_name}: row count mismatch — "
            f"ids={n_ids}, documents={n_docs}, embeddings={n_embs}."
        )


def validate_uniform_dimensions(
    dimensions: list[int],
    *,
    collection_name: str,
    summary: ValidationSummary,
) -> None:
    """Check that every vector in the collection shares the same dimension."""
    if not dimensions:
        return

    expected = dimensions[0]
    if all(d == expected for d in dimensions):
        summary.record_pass()
    else:
        unique = sorted(set(dimensions))
        summary.record_fail(
            f"{collection_name}: inconsistent embedding dimensions {unique}."
        )


def inspect_collection(
    client: ClientAPI,
    collection_name: str,
    summary: ValidationSummary,
) -> None:
    """Print collection-level stats, each record, and run validations."""
    print("=" * _LINE_WIDTH)
    print(f"Collection: {collection_name}")
    print("=" * _LINE_WIDTH)

    try:
        collection = open_collection_read_only(client, collection_name)
    except Exception as exc:
        summary.record_fail(
            f"Could not open collection '{collection_name}': {exc}"
        )
        print(f"  ERROR: Could not open collection: {exc}\n")
        return

    stored_count = collection.count()
    print(f"  Total stored records (collection.count()): {stored_count}")

    if stored_count == 0:
        print("  This collection is empty — no records to inspect.\n")
        return

    try:
        payload = fetch_all_records(collection)
    except Exception as exc:
        summary.record_fail(
            f"{collection_name}: failed to read records: {exc}"
        )
        print(f"  ERROR: Failed to retrieve records: {exc}\n")
        return

    ids = _payload_field_list(payload, "ids")
    documents = _payload_field_list(payload, "documents")
    metadatas = _payload_field_list(payload, "metadatas")
    raw_embeddings = _payload_field_list(payload, "embeddings")

    retrieved_vector_count = len(raw_embeddings)
    print(f"  Retrieved embedding vectors: {retrieved_vector_count}")
    print()

    validate_record_counts(
        ids,
        documents,
        raw_embeddings,
        collection_name=collection_name,
        summary=summary,
    )

    dimensions_seen: list[int] = []

    for index in range(len(ids)):
        chunk_id = str(ids[index])
        document_text = documents[index] if index < len(documents) else ""
        metadata = metadatas[index] if index < len(metadatas) else {}
        source = "unknown"
        if isinstance(metadata, dict):
            source = str(metadata.get("source", "unknown"))

        summary.records_inspected += 1

        print("-" * _LINE_WIDTH)
        print(f"  Chunk ID: {chunk_id}")
        print(f"  Source:   {source}")
        print("  Document chunk:")
        print(f"    {document_text!r}")

        vector = _embedding_as_sequence(
            raw_embeddings[index] if index < len(raw_embeddings) else None
        )

        if vector is None:
            summary.record_fail(
                f"{collection_name} / {chunk_id}: missing or invalid embedding."
            )
            print("  Embedding dimensions: (invalid / missing)")
            print("  First 10 values:      (n/a)")
            print()
            continue

        dimension = validate_embedding_vector(
            vector,
            chunk_id=chunk_id,
            collection_name=collection_name,
            summary=summary,
        )

        if dimension is None:
            print("  Embedding dimensions: (failed validation)")
            print("  First 10 values:      (n/a)")
            print()
            continue

        dimensions_seen.append(dimension)
        print(f"  Embedding dimensions: {dimension}")
        print(f"  First 10 values:      {_format_preview(vector, 10)}")
        print()

    validate_uniform_dimensions(
        dimensions_seen,
        collection_name=collection_name,
        summary=summary,
    )


def print_validation_summary(summary: ValidationSummary) -> None:
    """Final QA summary for the whole inspection run."""
    print("=" * _LINE_WIDTH)
    print("VALIDATION SUMMARY")
    print("=" * _LINE_WIDTH)
    print(f"  Total records inspected:     {summary.records_inspected}")
    print(f"  Validation checks passed:    {summary.checks_passed}")
    print(f"  Validation checks failed:    {summary.checks_failed}")

    if summary.failure_messages:
        print("\n  Failures:")
        for message in summary.failure_messages:
            print(f"    - {message}")
    else:
        print("\n  All validation checks passed.")

    print()


def main() -> int:
    """
    Entry point for python -m app.inspect_embeddings.

    Returns a process exit code: 0 if no validation failures, 1 otherwise.
    """
    print("ChromaDB embedding inspection (read-only)")
    print(f"Database path: {DB_PATH.resolve()}")
    print()

    summary = ValidationSummary()

    try:
        client = connect_to_chroma()
    except RuntimeError as error:
        print(f"Error: {error}")
        return 1

    try:
        collection_names = list_all_collections(client)
    except RuntimeError as error:
        print(f"Error: {error}")
        return 1

    if not collection_names:
        print("No collections found in the database.")
        print(
            "If you expected data here, run indexing first: "
            "python -m app.vector_store"
        )
        return 0

    print(f"Found {len(collection_names)} collection(s): {', '.join(collection_names)}")
    print()

    for name in collection_names:
        inspect_collection(client, name, summary)

    print_validation_summary(summary)

    return 1 if summary.checks_failed > 0 else 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except KeyboardInterrupt:
        print("\nInspection cancelled.")
        sys.exit(130)
    except Exception as error:
        # Catch unexpected errors so QA gets a readable message instead of a raw traceback.
        print(f"\nUnexpected error: {error}")
        sys.exit(1)
    else:
        sys.exit(exit_code)