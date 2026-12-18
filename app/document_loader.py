from pathlib import Path




DOCUMENT_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "documents"
)




def load_documents():


    documents = []


    for file in sorted(DOCUMENT_DIR.glob("*.txt")):


        text = file.read_text(encoding="utf-8")


        documents.append({
            "source": file.name,
            "text": text
        })


    return documents




if __name__ == "__main__":


    documents = load_documents()


    print(f"Total documents: {len(documents)}")


    for document in documents:
        print(document)