import json

from datasets import Dataset

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

from src.advanced_retriever import retrieve
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="llama3",
    temperature=0
)

questions = []
answers = []
contexts = []
ground_truths = []

with open("evaluation/dataset.json", "r") as f:
    dataset_json = json.load(f)

for item in dataset_json:

    question = item["question"]

    docs = retrieve(question)

    context = [
        doc.page_content
        for doc in docs
    ]

    prompt = f"""
Answer only from the provided context.

Context:
{' '.join(context)}

Question:
{question}
"""

    response = llm.invoke(prompt)

    questions.append(question)
    answers.append(response.content)
    contexts.append(context)
    ground_truths.append(item["ground_truth"])

dataset = Dataset.from_dict(
    {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
)

result = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ]
)

print("\nRAGAS RESULTS\n")
print(result)