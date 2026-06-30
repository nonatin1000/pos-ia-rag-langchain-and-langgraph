# RAG Básico com LangChain

**RAG** (Retrieval-Augmented Generation) combina **busca em base de conhecimento** com **geração por LLM**. Em vez de confiar só no conhecimento do modelo, você recupera trechos relevantes e os injeta no prompt — respostas mais precisas, atualizadas e auditáveis.

## Por que RAG?

| Problema do LLM puro | Como RAG resolve |
|----------------------|------------------|
| Conhecimento desatualizado (data de corte) | Busca em docs atualizados |
| Alucinações em fatos específicos | Resposta ancorada em trechos reais |
| Dados privados/internos | Sua base vira a fonte |
| Sem citação de fonte | Chunks recuperados são rastreáveis |

RAG **não treina** o modelo — ele **contextualiza** a inferência.

## Pipeline RAG em 4 etapas

Este projeto implementa o pipeline clássico em arquivos separados:

```
Load → Chunk → Index → Retrieve → (Generate)
```

### Etapa 1 — Load (`step1_load.py`)

Carrega documentos brutos do disco.

```python
from langchain_community.document_loaders import DirectoryLoader, TextLoader

loader = DirectoryLoader("data/", glob="**/*.md", loader_cls=TextLoader)
docs = loader.load()
```

Cada arquivo `.md` vira um `Document` com:

- `page_content`: texto completo do arquivo
- `metadata`: caminho, nome do arquivo, etc.

Neste projeto, os arquivos em `data/` (este documento, `01-o-que-e-langgraph.md`, `02-estado-e-reducers.md`) são a **fonte de conhecimento** do RAG.

### Etapa 2 — Chunk (`step2_chunk.py`)

Modelos e busca vetorial trabalham melhor com **pedaços menores**, não documentos inteiros.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
```

Parâmetros importantes:

- **chunk_size**: tamanho máximo de cada pedaço (em caracteres). 500 é conservador para estudo; produção usa 800–1500 conforme o modelo de embedding.
- **chunk_overlap**: sobreposição entre chunks consecutivos — evita cortar frases/concepts no meio e mantém contexto nas bordas.

`RecursiveCharacterTextSplitter` tenta quebrar em `\n\n`, depois `\n`, depois espaço — respeitando parágrafos quando possível.

### Etapa 3 — Index (`step3_index.py`)

Transforma chunks em **vetores** (embeddings) e armazena num **vector store**.

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=...,
    base_url="https://openrouter.ai/api/v1",
)
vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="chroma_db")
```

**Embedding**: função que mapeia texto → vetor numérico de alta dimensão. Textos semanticamente similares ficam próximos no espaço vetorial.

**Chroma**: banco vetorial local, persiste em `chroma_db/`. Alternativas: Pinecone, Weaviate, Qdrant, pgvector.

O projeto usa OpenRouter como proxy para o modelo `text-embedding-3-small` — mesma API key do chat.

### Etapa 4 — Retrieve (`step4_retrieve.py`)

Dada uma pergunta, busca os chunks mais similares.

```python
vectorstore = Chroma(persist_directory="chroma_db")
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke("O que é LangGraph?")
```

- **k=3**: retorna os 3 chunks mais relevantes (top-k).
- A pergunta também vira embedding; o retriever faz **similaridade por cosseno** (ou distância euclidiana) contra todos os vetores indexados.

## Etapa 5 — Generate (próximo passo)

O pipeline atual para no retrieve. A etapa final monta um prompt:

```
Contexto:
{chunk1}
{chunk2}
{chunk3}

Pergunta: {pergunta}

Responda usando apenas o contexto acima.
```

E envia ao LLM (como no `mock_graph.py` via OpenRouter). Isso será o grafo completo em `rag_graph.py`.

## Fluxo visual

```
[data/*.md]
    │  DirectoryLoader
    ▼
[Documents]
    │  TextSplitter (500/50)
    ▼
[Chunks]
    │  Embeddings + Chroma
    ▼
[Vector Store — chroma_db/]
    │  retriever.invoke(query)
    ▼
[Top-k chunks]
    │  prompt + LLM
    ▼
[Resposta]
```

## Conceitos-chave

### Document vs Chunk

- **Document**: unidade de carga (1 arquivo = 1 doc, tipicamente).
- **Chunk**: sub-unidade para indexação. Um doc gera N chunks.

### Retriever vs Vector Store

- **Vector store**: armazena e busca vetores.
- **Retriever**: interface LangChain (`invoke(query) → list[Document]`) que abstrai a busca. Permite trocar Chroma por outro backend sem mudar o grafo.

### Similaridade semântica vs keyword

Busca por palavra-chave (BM25) encontra match exato. Embeddings capturam **significado** — "grafos de estado" encontra conteúdo sobre LangGraph mesmo sem a palavra exata na query.

Híbrido (semântico + keyword) é comum em produção.

## Boas práticas para estudo e produção

1. **Qualidade dos docs**: garbage in, garbage out. Markdown estruturado com títulos ajuda o splitter.
2. **Metadata**: preserve `source` nos chunks para citar de onde veio a resposta.
3. **k adequado**: muito baixo perde contexto; muito alto polui o prompt e gasta tokens.
4. **Reindexar**: ao alterar arquivos em `data/`, rode load → chunk → index de novo.
5. **Avaliar**: teste perguntas conhecidas e verifique se os chunks certos sobem no top-k.

## RAG + LangGraph

Separar retrieve e generate em **nós distintos** de um grafo traz benefícios:

- Adicionar nó de **re-ranking** entre retrieve e generate
- **Loop**: se a resposta for fraca, reformular query e buscar de novo
- **Routing**: perguntas triviais vão direto ao LLM; factuais passam pelo retriever
- **Observabilidade**: cada nó aparece no trace do LangSmith

Estado típico:

```python
class RAGState(TypedDict):
    question: str
    documents: list[str]
    answer: str
```

## Testando este projeto

1. Gere/atualize os `.md` em `data/` (conteúdo de estudo).
2. `python langchain/step1_load.py` — confirme quantos docs carregou.
3. `python langchain/step2_chunk.py` — veja quantos chunks.
4. `python langchain/step3_index.py` — persiste no Chroma.
5. `python langchain/step4_retrieve.py` — teste queries como "O que é LangGraph?" ou "como funcionam reducers?".

## Resumo

**RAG = carregar documentos, dividir em chunks, indexar como vetores, recuperar os mais relevantes para uma pergunta e gerar resposta com LLM usando esse contexto.** LangChain fornece os blocos (loaders, splitters, embeddings, vector stores, retrievers); LangGraph orquestra o fluxo completo como grafo de estado.
