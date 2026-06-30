"""Etapa 1: carrega os arquivos .md da apostila."""

from rag_setup import load_documents

docs = load_documents()
print(len(docs), docs[0].page_content[:200], "...")
