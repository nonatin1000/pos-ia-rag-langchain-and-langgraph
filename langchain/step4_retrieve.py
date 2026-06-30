"""Etapa 4: testa a busca por similaridade no Chroma."""

from rag_setup import get_retriever

docs = get_retriever().invoke("O que é LangGraph?")

for doc in docs:
    print(doc.page_content[:200], "\n\n---\n\n")
