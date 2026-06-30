"""Grafo simples: pergunta vai direto para o LLM, sem RAG."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import END, START, MessagesState, StateGraph

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

llm = ChatOpenRouter(
    model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
    temperature=0.3,
    max_tokens=500,
    api_key=os.environ["OPENROUTER_API_KEY"],
)


def call_model(state: MessagesState) -> MessagesState:
    """Nó do grafo: envia as mensagens ao LLM e retorna a resposta."""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")
builder.add_edge("call_model", END)
graph = builder.compile()

if __name__ == "__main__":
    pergunta = " ".join(sys.argv[1:]) or "O que é LangGraph em uma frase?"
    result = graph.invoke({"messages": [HumanMessage(content=pergunta)]})
    print(result["messages"][-1].content)
