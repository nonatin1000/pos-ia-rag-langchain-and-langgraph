"""Grafo RAG com LangGraph: busca na apostila e gera resposta."""

import sys
from pathlib import Path
from typing import NotRequired

# langgraph dev carrega o grafo a partir da raiz do projeto
_LANGCHAIN_DIR = Path(__file__).resolve().parent
if str(_LANGCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_LANGCHAIN_DIR))

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from rag_setup import RAG_PROMPT, format_context, get_llm, get_retriever

retriever = get_retriever()
llm = get_llm()


class RAGState(MessagesState):
    """Estado do grafo: mensagens do chat + trechos recuperados."""

    documents: NotRequired[list[str]]
    question: NotRequired[str]


def _message_text(message) -> str:
    """Extrai o texto de uma mensagem (objeto ou dict do Studio)."""    

    if isinstance(message, dict):
        content = message.get("content", "")
    else:
        content = message.content

    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return " ".join(parts).strip()
    return ""


def _is_human_message(message) -> bool:
    """Verifica se a mensagem é do usuário."""
    if isinstance(message, dict):
        return message.get("type") == "human" or message.get("role") in (
            "user",
            "human",
        )
    return getattr(message, "type", None) == "human"


def _get_question(state: RAGState) -> str | None:
    """Pega a última pergunta do usuário no estado."""
    if question := state.get("question"):
        if question.strip():
            return question.strip()

    for message in reversed(state.get("messages") or []):
        if _is_human_message(message):
            text = _message_text(message)
            if text:
                return text
    return None


def retrieve(state: RAGState) -> RAGState:
    """Nó do grafo: busca trechos relevantes no Chroma."""
    question = _get_question(state)
    if not question:
        return {"documents": []}

    docs = retriever.invoke(question)
    return {"documents": [doc.page_content for doc in docs]}


def generate(state: RAGState) -> RAGState:
    """Nó do grafo: monta o prompt com contexto e chama o LLM."""
    question = _get_question(state)
    if not question:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "Digite uma pergunta sobre a apostila. "
                        "No modo Chat, use o campo de texto. "
                        'No modo Graph: {"messages": [{"type": "human", "content": "..."}]}'
                    )
                )
            ]
        }

    documents = state.get("documents") or []

    if not documents:
        return {
            "messages": [
                AIMessage(
                    content="Não encontrei trechos. Rode: python step3_index.py"
                )
            ]
        }

    context = format_context(documents)
    messages = RAG_PROMPT.format_messages(context=context, question=question)
    response = llm.invoke(messages)
    return {"messages": [AIMessage(content=response.content)]}


builder = StateGraph(RAGState)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)
graph = builder.compile()

if __name__ == "__main__":
    pergunta = " ".join(sys.argv[1:]) or "O que é LangGraph?"
    result = graph.invoke(
        {"messages": [HumanMessage(content=pergunta)], "documents": []}
    )
    print(result["messages"][-1].content)
