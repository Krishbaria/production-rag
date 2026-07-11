print("STARTING SCRIPT")

from rank_bm25 import BM25Okapi
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

from src.config import *

print("IMPORTS DONE")

print("Loading embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

print("Connecting to Qdrant...")

db = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME
)

print("Loading documents for BM25 index...")

# Fetch documents from Qdrant
docs = db.similarity_search(
    query="document",
    k=100
)

if not docs:
    raise ValueError(
        "No documents found in Qdrant. Run ingest.py first."
    )

texts = [doc.page_content for doc in docs]

tokenized_docs = [
    text.lower().split()
    for text in texts
]

bm25 = BM25Okapi(tokenized_docs)

print(f"BM25 index created with {len(texts)} chunks")


def vector_search(query, k=5):
    """
    Dense retrieval using vector embeddings.
    """
    return db.similarity_search(
        query=query,
        k=k
    )


def bm25_search(query, k=5):
    """
    Sparse retrieval using BM25.
    """
    query_tokens = query.lower().split()

    scores = bm25.get_scores(query_tokens)

    ranked_results = sorted(
        zip(scores, docs),
        key=lambda x: x[0],
        reverse=True
    )

    return [
        doc
        for score, doc in ranked_results[:k]
    ]


def hybrid_search(query, k=5):
    """
    Combine vector search and BM25 search.
    Remove duplicates.
    """

    dense_docs = vector_search(query, k)
    sparse_docs = bm25_search(query, k)

    unique_docs = []
    seen = set()

    for doc in dense_docs + sparse_docs:

        content = doc.page_content.strip()

        if content not in seen:
            seen.add(content)
            unique_docs.append(doc)

    return unique_docs[:k]


if __name__ == "__main__":

    while True:

        query = input("\nEnter Query (or 'exit'): ")

        if query.lower() == "exit":
            break

        results = hybrid_search(query)

        print(f"\nRetrieved {len(results)} chunks\n")

        for idx, doc in enumerate(results, start=1):

            print("=" * 80)
            print(f"Chunk {idx}")
            print("=" * 80)

            print(doc.page_content[:500])
            print()