from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

from config import *

print("Loading PDF...")

loader = PyPDFLoader("data/sample.pdf")
docs = loader.load()

print(f"Pages loaded: {len(docs)}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

print(f"Chunks created: {len(chunks)}")

# Phase 7
embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

# Phase 8
QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME
)

print("Documents stored in Qdrant successfully!")