import argparse


from app.embedding_client import generate_embedding
from app.vector_store import get_collection




def retrieve(question: str, top_k: int = 3):


    if top_k < 1:
        raise ValueError("top_k must be at least 1")


    collection = get_collection()


    count = collection.count()


    if count == 0:
        return []


    query_embedding = generate_embedding(question)


    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )


    retrieved_chunks = []


    for index, document in enumerate(
        results["documents"][0]
    ):


        retrieved_chunks.append({
            "chunk_id": results["ids"][0][index],
            "source": (
                results["metadatas"][0][index]["source"]
            ),
            "text": document,
            "distance": (
                results["distances"][0][index]
            )
        })


    return retrieved_chunks




if __name__ == "__main__":


    parser = argparse.ArgumentParser()


    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=3)


    args = parser.parse_args()


    results = retrieve(args.question, args.top_k)


    for index, result in enumerate(results, start=1):


        print("-" * 50)
        print(f"Rank: {index}")
        print(f"Source: {result['source']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Distance: {result['distance']:.4f}")
        print(result["text"])