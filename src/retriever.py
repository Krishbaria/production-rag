from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

from config import *

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

db = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME
)

retriever = db.as_retriever(
    search_kwargs={"k": 5}
)

query = "What is this document about?"

docs = retriever.invoke(query)

print(f"\nRetrieved {len(docs)} documents\n")

for i, doc in enumerate(docs):
    print("=" * 50)
    print(f"Chunk {i+1}")
    print(doc.page_content[:300])