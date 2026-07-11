from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="llama3",
    temperature=0
)


def decompose_query(query):

    prompt = f"""
Break the following question into smaller retrieval-friendly questions.

Return one question per line.

Question:
{query}
"""

    response = llm.invoke(prompt)

    sub_queries = [
        q.strip("- ")
        for q in response.content.split("\n")
        if q.strip()
    ]

    return sub_queries


if __name__ == "__main__":

    query = input("Question: ")

    sub_queries = decompose_query(query)

    print("\nGenerated Queries:\n")

    for q in sub_queries:
        print(q)