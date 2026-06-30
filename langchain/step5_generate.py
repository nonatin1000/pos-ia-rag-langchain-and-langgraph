"""Etapa 5: RAG completo em script (busca + LLM, sem grafo)."""

import sys

from rag_setup import RAG_PROMPT, format_context, get_llm, get_retriever

pergunta = " ".join(sys.argv[1:]) or "O que é LangGraph?"
docs = get_retriever().invoke(pergunta)
context = format_context([doc.page_content for doc in docs])

messages = RAG_PROMPT.format_messages(context=context, question=pergunta)
resposta = get_llm().invoke(messages)

print(resposta.content)
