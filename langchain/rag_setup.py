"""Configuração compartilhada do pipeline RAG."""

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

load_dotenv(BASE_DIR.parent / ".env")

RAG_PROMPT = ChatPromptTemplate.from_template("""
Você é um tutor que responde com base na apostila abaixo.

Regras:
- Use TODOS os trechos relevantes para montar a resposta.
- Se a pergunta for ampla, liste e explique cada conceito encontrado.
- Não responda com apenas uma frase isolada.
- Se não houver informação suficiente, diga: "Não encontrei na apostila."

Trechos da apostila:
{context}

Pergunta: {question}
""")


def format_context(documents: list[str]) -> str:
    """Junta trechos únicos, numerados, para o LLM usar tudo."""
    seen: set[str] = set()
    parts: list[str] = []
    for doc in documents:
        text = doc.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        parts.append(f"[Trecho {len(parts) + 1}]\n{text}")
    return "\n\n".join(parts)


def load_documents():
    """Lê todos os arquivos .md da pasta data/."""
    loader = DirectoryLoader(
        str(DATA_DIR), glob="**/*.md", loader_cls=TextLoader
    )
    return loader.load()


def chunk_documents(docs):
    """Divide os documentos em pedaços menores para busca."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    )
    return splitter.split_documents(docs)


def _embeddings():
    """Cria o modelo de embeddings via OpenRouter."""
    return OpenAIEmbeddings(
        model="openai/text-embedding-3-small",
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
    )


def index_documents(chunks, *, reset=True):
    """Salva os chunks no Chroma. Se reset=True, apaga o índice antigo."""
    if reset and CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    vectorstore = Chroma.from_documents(
        chunks, _embeddings(), persist_directory=str(CHROMA_DIR)
    )
    return vectorstore._collection.count()


def get_retriever(k=6):
    """Abre o Chroma e retorna buscador com diversidade (MMR)."""
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=_embeddings(),
    )
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": k * 4},
    )


def get_llm():
    """Retorna o modelo de chat configurado no OpenRouter."""
    return ChatOpenRouter(
        model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        temperature=0.2,
        max_tokens=800,
        api_key=os.environ["OPENROUTER_API_KEY"],
    )
