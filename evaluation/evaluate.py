import json

from src.advanced_retriever import retrieve
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="llama3",
    temperature=0
)

with open("evaluation/dataset.json", "r") as f:
    dataset = json.load(f)

for item in dataset:

    question = item["question"]
    ground_truth = item["ground_truth"]

    docs = retrieve(question)

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    prompt = f"""
Answer ONLY using the provided context.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    print("=" * 80)
    print("QUESTION:")
    print(question)

    print("\nGROUND TRUTH:")
    print(ground_truth)

    print("\nMODEL ANSWER:")
    print(response.content)

    print("=" * 80)