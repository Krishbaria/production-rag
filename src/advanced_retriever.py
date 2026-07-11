from src.hybrid_retriever import hybrid_search
from src.query_decomposer import decompose_query
from src.reranker import rerank


def retrieve(query):

    sub_queries = decompose_query(query)

    all_docs = []
    seen = set()

    for q in sub_queries:

        docs = hybrid_search(q)

        for doc in docs:

            content = doc.page_content

            if content not in seen:

                seen.add(content)
                all_docs.append(doc)

    return rerank(
        query,
        all_docs,
        top_k=5
    )