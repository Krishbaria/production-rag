from fastapi import FastAPI
from pydantic import BaseModel

from langchain_ollama import ChatOllama
from src.advanced_retriever import retrieve

app = FastAPI(
    title="Production RAG API",
    version="1.0.0"
)

llm = ChatOllama(
    model="llama3",
    temperature=0
)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "Production RAG API Running"
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):

    query = request.question

    docs = retrieve(query)

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    prompt = f"""
You are a helpful assistant.

Answer ONLY using the provided context.

If the answer is not present in the context, say:
"I could not find that information in the provided document."

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)

    sources = [
        doc.page_content[:200]
        for doc in docs
    ]

    return {
        "question": query,
        "answer": response.content,
        "num_chunks": len(docs),
        "sources": sources
    }