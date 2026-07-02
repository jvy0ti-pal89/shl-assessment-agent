import os

from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# ------------------------
# Load Environment
# ------------------------
load_dotenv()

# ------------------------
# Embedding Model
# ------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ------------------------
# Load ChromaDB
# ------------------------
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings,
    collection_name="shl_catalog",
)


def retrieve_assessments(query: str, k: int = 5):
    """
    Retrieve the top-k most relevant SHL assessments.
    """
    results = vectorstore.similarity_search(
        query=query,
        k=k
    )

    return results

if __name__ == "__main__":

    docs = retrieve_assessments(
        "Java developer with leadership skills"
    )

    for i, doc in enumerate(docs, start=1):
        print("=" * 50)
        print(f"Result {i}")
        print(doc.metadata)
        print(doc.page_content[:300])