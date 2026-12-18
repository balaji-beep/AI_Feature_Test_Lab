from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


from app.document_loader import load_documents




def chunk_documents(
    documents,
    chunk_size=200,
    chunk_overlap=40
):


    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )


    chunks = []


    for document in documents:


        parts = splitter.split_text(document["text"])


        for index, part in enumerate(parts, start=1):


            chunks.append({
                "chunk_id": (
                    f"{document['source']}chunk{index}"
                ),
                "source": document["source"],
                "text": part
            })


    return chunks




if __name__ == "__main__":


    documents = load_documents()
    chunks = chunk_documents(documents)


    print(f"Total chunks: {len(chunks)}")


    for chunk in chunks:


        print("-" * 50)
        print(f"ID: {chunk['chunk_id']}")
        print(f"Source: {chunk['source']}")
        print(f"Length: {len(chunk['text'])}")
        print(chunk["text"])