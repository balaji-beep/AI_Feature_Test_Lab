import hashlib
from pathlib import Path

import chromadb

from app.config import Config
from app.document_loader import load_documents
from app.chunker import chunk_documents
from app.embedding_client import get_embedding


# Define where the database will be stored.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "chroma_db"


def get_collection_name():
    """
    Create a separate collection for each embedding model.
    """

    model = Config.EMBED_MODEL.strip()

    if model.lower() == "auto":
        raise ValueError(
            "Configure an explicit EMBED_MODEL before indexing."
        )

    model_id = hashlib.sha256(
        model.encode("utf-8")
    ).hexdigest()[:16]

    return f"oakwood_chunks_{model_id}"


def get_client():
    """
    Connect to the persistent local Chroma database.
    """

    return chromadb.PersistentClient(
        path=str(DB_PATH)
    )


def get_collection():
    """
    Open an existing indexed collection.
    """

    return get_client().get_collection(
        name=get_collection_name(),
        embedding_function=None
    )


def index_documents():
    """
    Load, chunk, embed and index our source documents.
    """

    collection_name = get_collection_name()

    # Step 1: Load source documents.
    documents = load_documents()

    print(f"Documents loaded: {len(documents)}")

    # Step 2: Generate chunks.
    chunks = chunk_documents(documents)

    if not chunks:
        raise ValueError("No chunks available for indexing.")

    print(f"Chunks generated: {len(chunks)}")

    ids = []
    texts = []
    embeddings = []
    metadatas = []

    # Step 3: Generate an embedding for every chunk.
    for index, chunk in enumerate(chunks, start=1):

        print(
            f"Embedding chunk {index}/{len(chunks)}: "
            f"{chunk['chunk_id']}"
        )

        vector = get_embedding(chunk["text"])

        ids.append(str(chunk["chunk_id"]))
        texts.append(chunk["text"])
        embeddings.append(vector)

        metadatas.append({
            "source": chunk["source"]
        })

    # Verify that every vector has the same dimensions.
    dimensions = len(embeddings[0])

    if any(len(v) != dimensions for v in embeddings):
        raise ValueError("Embedding dimension mismatch.")

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    # Step 4: Create or open the database collection.
    client = get_client()

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
        metadata={
            "embedding_model": Config.EMBED_MODEL.strip()
        }
    )

    # Step 5: Insert or update the records.
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    # Step 6: Remove records no longer present in the source.
    existing_ids = collection.get()["ids"]

    stale_ids = sorted(set(existing_ids) - set(ids))

    if stale_ids:
        collection.delete(ids=stale_ids)

    # Validate indexing completeness.
    stored_count = collection.count()

    if stored_count != len(ids):
        raise RuntimeError(
            f"Indexing validation failed. "
            f"Expected {len(ids)} chunks, "
            f"but found {stored_count}."
        )

    # Step 7: Display the indexing summary.
    print("\nIndexing completed successfully.")
    print(f"Embedding model: {Config.EMBED_MODEL}")
    print(f"Embedding dimensions: {dimensions}")
    print(f"Collection: {collection_name}")
    print(f"Stored chunks: {stored_count}")
    print(f"Stale records removed: {len(stale_ids)}")
    print(f"Database path: {DB_PATH}")

    return stored_count


if __name__ == "__main__":
    index_documents()