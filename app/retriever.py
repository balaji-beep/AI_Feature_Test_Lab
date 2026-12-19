"""
Semantic retrieval over indexed document chunks (ChromaDB + FreeLLMAPI embeddings).

Terminal usage (from project root):

    python -m app.retriever "What is the minimum investment?" --top-k 3

This module only retrieves chunks — it does not call an LLM to generate an answer.
"""

from __future__ import annotations

import argparse

from chromadb.errors import NotFoundError

from app.embedding_client import get_embedding
from app.vector_store import get_collection


def retrieve(question: str, top_k: int = 3) -> list[dict]:
    """
    Find the top-k chunks whose embeddings are closest to the question.

    Returns a list of dicts, newest rank first (1 = best match), each with:
      rank, chunk_id, source, text, cosine_distance, cosine_similarity

    Chroma is configured for cosine space; similarity is computed as (1 - distance).
    """
    # --- Validate inputs ------------------------------------------------------
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty. Provide a non-empty string.")

    # Reject bool because bool is a subclass of int in Python.
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k must be an integer.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    cleaned_question = question.strip()

    # --- Open the indexed collection ------------------------------------------
    # get_collection() opens an existing collection for the current EMBED_MODEL.
    try:
        collection = get_collection()
    except NotFoundError as exc:
        raise RuntimeError(
            "No vector index found for this embedding model. "
            "Create it first with: python -m app.vector_store"
        ) from exc

    total_records = collection.count()

    # Empty index: nothing to search (not an error — caller/CLI can explain).
    if total_records == 0:
        return []

    # --- Embed the question with the same API/model used at index time --------
    query_vector = get_embedding(cleaned_question)

    # --- Similarity search ----------------------------------------------------
    # We pass our own query embedding; Chroma does not re-embed the question.
    n_results = min(top_k, total_records)
    search_results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    ids_batch = search_results.get("ids") or []
    if not ids_batch or not ids_batch[0]:
        return []

    results: list[dict] = []

    for index, chunk_id in enumerate(ids_batch[0]):
        distance = float(search_results["distances"][0][index])
        metadata = search_results["metadatas"][0][index] or {}
        document_text = search_results["documents"][0][index]

        # Cosine distance in [0, 2] for normalized vectors; similarity is a handy teaching scale.
        similarity = 1.0 - distance

        results.append(
            {
                "rank": index + 1,
                "chunk_id": chunk_id,
                "source": metadata.get("source", "unknown"),
                "text": document_text,
                "cosine_distance": distance,
                "cosine_similarity": similarity,
            }
        )

    return results


def _print_results(question: str, results: list[dict], top_k: int) -> None:
    """Human-readable output for learners running retrieval from the terminal."""
    print("=" * 60)
    print("Semantic retrieval results")
    print("=" * 60)
    print(f"Question: {question.strip()}")
    print(f"Requested top_k: {top_k}")

    if not results:
        print("\nNo chunks retrieved.")
        print(
            "The collection exists but has no records, or the query returned no matches. "
            "If you have not indexed yet, run: python -m app.vector_store"
        )
        return

    print(f"\nShowing {len(results)} chunk(s):\n")

    for item in results:
        print("-" * 60)
        print(f"Rank:              {item['rank']}")
        print(f"Chunk ID:          {item['chunk_id']}")
        print(f"Source:            {item['source']}")
        print(f"Cosine distance:   {item['cosine_distance']:.6f}")
        print(f"Cosine similarity: {item['cosine_similarity']:.6f}")
        print("\nText:")
        print(item["text"])
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Retrieve the most relevant document chunks for a question."
    )
    parser.add_argument(
        "question",
        help="Natural-language question to search for",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="How many chunks to return (default: 3)",
    )

    args = parser.parse_args()

    try:
        hits = retrieve(args.question, args.top_k)
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error

    _print_results(args.question, hits, args.top_k)