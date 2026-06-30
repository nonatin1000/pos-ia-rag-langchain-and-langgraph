"""Etapa 2: divide os documentos em chunks."""

from rag_setup import chunk_documents, load_documents

chunks = chunk_documents(load_documents())
print(len(chunks), "chunks criados")
