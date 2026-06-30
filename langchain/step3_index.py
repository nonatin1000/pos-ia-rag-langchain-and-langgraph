"""Etapa 3: indexa os chunks no Chroma (vetores)."""

from rag_setup import chunk_documents, index_documents, load_documents

chunks = chunk_documents(load_documents())
total = index_documents(chunks)
print(total, "vetores indexados")
