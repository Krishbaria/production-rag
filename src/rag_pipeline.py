from langchain_ollama import ChatOllama
from advanced_retriever import retrieve

llm = ChatOllama(
    model="llama3",
    temperature=0
)

while True:

    query = input("\nQuestion: ")

    if query.lower() == "exit":
        break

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

    print("\nAnswer:\n")
    print(response.content)