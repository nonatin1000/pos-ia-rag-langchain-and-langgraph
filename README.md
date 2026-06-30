# pos-ia

Projeto de estudo com **LangChain**, **LangGraph** e **RAG** (Retrieval-Augmented Generation).

Um assistente responde perguntas com base em uma apostila local (`langchain/data/*.md`), usando **OpenRouter** como provedor de LLM e **LangSmith Studio** para visualizar os grafos.

> **Em uma frase:** Apostila (.md) → chunks → vetores (Chroma) → busca por similaridade → contexto + pergunta → LLM → resposta.

## Conceitos

| Conceito | O que é neste projeto |
|----------|---------------------|
| **LangGraph** | Orquestra o fluxo em nós (`retrieve` → `generate`) |
| **RAG** | Busca trechos na apostila antes de chamar o LLM |
| **Vector store** | Chroma guarda embeddings dos chunks em `chroma_db/` |
| **OpenRouter** | API unificada para modelos (GPT, Claude, etc.) |
| **MMR** | Busca trechos diversos (menos repetidos) no retrieve |
| **MessagesState** | Estado do chat com histórico de mensagens |
| **Embedding** | Vetor numérico que representa o significado do texto |

## Estrutura

```
pos-ia/
├── langchain/
│   ├── data/                  # Apostila (fonte do RAG)
│   │   ├── 01-o-que-e-langgraph.md
│   │   ├── 02-estado-e-reducers.md
│   │   └── 03-rag-basico.md
│   ├── rag_setup.py           # Config compartilhada do pipeline
│   ├── step1_load.py          # Etapa 1: carregar documentos
│   ├── step2_chunk.py         # Etapa 2: dividir em chunks
│   ├── step3_index.py         # Etapa 3: indexar no Chroma
│   ├── step4_retrieve.py      # Etapa 4: buscar trechos
│   ├── step5_generate.py      # Etapa 5: RAG linear (sem grafo)
│   ├── mock_graph.py          # Grafo simples: LLM direto
│   ├── rag_graph.py           # Grafo RAG: retrieve → generate
│   └── chroma_db/             # Índice vetorial (gerado pelo step3)
├── langgraph.json             # Config do LangGraph Studio
├── .env                       # Chaves (não commitar)
└── requirements.txt
```

---

## Overview do fluxo

O projeto tem **duas fases**: preparar a base de conhecimento (offline) e responder perguntas (online). O LangGraph entra só na fase online, orquestrando os nós `retrieve` e `generate`.

### Fase 1 — Offline (preparar a base)

Roda **uma vez** (ou sempre que editar arquivos em `data/`):

```mermaid
flowchart LR
    A["data/*.md"] --> B["step1: load"]
    B --> C["step2: chunk"]
    C --> D["step3: index"]
    D --> E["chroma_db/"]
```

| Step | Arquivo | O que faz | Função em `rag_setup.py` |
|------|---------|-----------|--------------------------|
| 1 | `step1_load.py` | Lê os `.md` da apostila | `load_documents()` |
| 2 | `step2_chunk.py` | Divide em pedaços de ~500 chars | `chunk_documents()` |
| 3 | `step3_index.py` | Gera embeddings e salva no disco | `index_documents()` |

**Conceitos desta fase:**

- **Document** — um arquivo inteiro carregado
- **Chunk** — pedaço menor, melhor para busca precisa
- **Embedding** — vetor que representa o *significado* do texto
- **Chroma** — banco vetorial local em `chroma_db/`

**Parâmetros importantes:** `chunk_size=500`, `chunk_overlap=50` (sobreposição evita cortar ideias no meio); `reset=True` no index apaga o índice antigo antes de reindexar.

### Fase 2 — Online (responder perguntas)

```mermaid
flowchart TB
    Q["Pergunta do usuário"] --> R["Retriever MMR, k=6"]
    R --> C["format_context()"]
    C --> P["RAG_PROMPT + LLM"]
    P --> A["Resposta"]
    E["chroma_db/"] --> R
```

| Step | Arquivo | O que faz |
|------|---------|-----------|
| 4 | `step4_retrieve.py` | Só busca — testa se o Chroma acha trechos certos |
| 5 | `step5_generate.py` | RAG completo em script linear (sem grafo) |

O **retriever MMR** busca `fetch_k=24` candidatos e devolve `k=6` trechos **diversos** — útil em perguntas amplas como *"Conceitos fundamentais"*.

### `rag_setup.py` — coração compartilhado

| Função | O que faz |
|--------|-----------|
| `load_documents()` | Lê os `.md` de `data/` |
| `chunk_documents()` | Divide em pedaços de ~500 caracteres |
| `index_documents()` | Salva vetores no Chroma (apaga índice antigo) |
| `get_retriever()` | Busca 6 trechos com MMR (diversidade) |
| `get_llm()` | Retorna o ChatOpenRouter configurado |
| `format_context()` | Numera e deduplica trechos para o prompt |
| `RAG_PROMPT` | Template que instrui o LLM a usar todos os trechos |

### Os dois grafos LangGraph

Registrados em `langgraph.json` para o LangSmith Studio:

```mermaid
flowchart TB
    subgraph mock["mock_graph — sem RAG"]
        M1[START] --> M2[call_model]
        M2 --> M3[END]
    end

    subgraph rag["rag_graph — com RAG"]
        R1[START] --> R2[retrieve]
        R2 --> R3[generate]
        R3 --> R4[END]
    end
```

| Grafo | Fluxo | Uso |
|-------|-------|-----|
| `mock_graph` | `START → call_model → END` | LLM sem apostila — baseline para comparar |
| `rag_graph` | `START → retrieve → generate → END` | RAG com apostila |

### Estado e nós do `rag_graph`

```python
class RAGState(MessagesState):
    documents: NotRequired[list[str]]   # trechos do Chroma
    question: NotRequired[str]          # opcional (CLI)
```

**Fluxo do estado:**

```
Entrada:  { messages: [HumanMessage("O que é reducer?")] }
              ↓ retrieve
          { documents: ["trecho1...", "trecho2...", ...] }
              ↓ generate
          { messages: [..., AIMessage("Resposta baseada na apostila")] }
```

| Nó | Responsabilidade |
|----|------------------|
| `retrieve` | Extrai a pergunta (`_get_question`), busca no Chroma, retorna `documents` |
| `generate` | Formata contexto, monta `RAG_PROMPT`, chama LLM, retorna `AIMessage` |

### Duas formas de executar o mesmo RAG

| Modo | Comando | Quando usar |
|------|---------|-------------|
| Script linear | `python step5_generate.py "pergunta"` | Entender RAG sem grafo |
| Grafo | `python rag_graph.py "pergunta"` | Ver LangGraph em ação |
| Studio | `langgraph dev` → modo Chat | Debug visual, histórico |

O `step5` e o `rag_graph` fazem a mesma coisa — a diferença é só a **orquestração** (sequência manual vs nós + estado).

### Ordem de aprendizado sugerida

```mermaid
flowchart TD
    A["1. mock_graph — LLM puro"] --> B["2. step1→3 — pipeline de dados"]
    B --> C["3. step4 — só retrieval"]
    C --> D["4. step5 — RAG linear"]
    D --> E["5. rag_graph — RAG com grafo"]
    E --> F["6. Studio — chat interativo"]
```

### Ideias para fixar

| Conceito | Onde você viu |
|----------|---------------|
| **RAG** | Buscar contexto antes de gerar |
| **Pipeline ETL de texto** | load → chunk → index |
| **Vector store** | Chroma + embeddings |
| **LangGraph** | Nós, arestas, estado tipado |
| **MessagesState** | Chat com histórico de mensagens |
| **Separação offline/online** | Indexar uma vez, consultar muitas |

---

## Quiz prático

Use este quiz para validar o aprendizado. Tente responder **sem olhar o código**; depois confira executando os comandos.

### Parte 1 — Conceitos (respostas no final)

1. Por que dividimos os `.md` em chunks em vez de indexar o arquivo inteiro?
2. O que o embedding representa e para que serve no retrieve?
3. Qual a diferença entre `mock_graph` e `rag_graph`?
4. O que muda no estado do grafo entre o nó `retrieve` e o nó `generate`?
5. Por que `RAGState` herda `MessagesState`?
6. O que é MMR e por que usamos em vez de busca por similaridade simples?
7. O que acontece se rodar `rag_graph` sem ter executado `step3_index.py`?
8. Qual a diferença entre `step5_generate.py` e `rag_graph.py`?

### Parte 2 — Mão na massa

Execute cada item e verifique se o resultado bate com o esperado.

| # | Comando | O que você deve observar |
|---|---------|--------------------------|
| 1 | `python step1_load.py` | Número de documentos = quantidade de `.md` em `data/` (3) |
| 2 | `python step2_chunk.py` | Vários chunks criados a partir dos 3 arquivos |
| 3 | `python step3_index.py` | Mensagem com total de vetores indexados (~39) |
| 4 | `python step4_retrieve.py "O que é LangGraph?"` | Trechos sobre grafos, nós e arestas da apostila |
| 5 | `python step5_generate.py "O que são reducers?"` | Resposta citando conceitos de `02-estado-e-reducers.md` |
| 6 | `python mock_graph.py "O que é LangGraph?"` | Resposta genérica do modelo — **sem** garantia de usar a apostila |
| 7 | `python rag_graph.py "O que é LangGraph?"` | Resposta alinhada ao conteúdo indexado |
| 8 | Edite um `.md`, rode `step3_index.py` de novo | Contagem de vetores pode mudar; perguntas sobre o trecho novo passam a funcionar |

### Parte 3 — Perguntas para o Studio

No `langgraph dev`, selecione `rag_graph`, **New thread**, modo **Chat**:

| Pergunta | O que validar no trace |
|----------|------------------------|
| `O que é LangGraph?` | `retrieve` trouxe trechos de `01-o-que-e-langgraph.md` |
| `O que são reducers?` | Trechos de `02-estado-e-reducers.md` |
| `Como funciona RAG?` | Trechos de `03-rag-basico.md` |
| `Quais são os conceitos fundamentais do LangGraph?` | Vários trechos diversos (MMR); resposta lista múltiplos conceitos |
| *(enviar sem digitar nada no Graph mode)* | Mensagem pedindo para digitar uma pergunta |

### Parte 4 — Diagnóstico rápido

| Sintoma | Causa provável | O que fazer |
|---------|----------------|-------------|
| `Não encontrei trechos` | `chroma_db/` vazio ou ausente | `python step3_index.py` |
| Resposta inventada / genérica | Usando `mock_graph` ou RAG sem contexto | Usar `rag_graph` e checar `retrieve` |
| Resposta incompleta | Poucos trechos ou pergunta muito vaga | Pergunta mais específica; reindexar |
| Resposta estranha no Studio | Thread antiga com histórico ruim | **New thread** |
| `No module named 'rag_setup'` | `langgraph dev` fora da raiz | Rodar na pasta `pos-ia/` |

### Gabarito — Parte 1

<details>
<summary>Clique para ver as respostas</summary>

1. **Chunks** permitem busca por similaridade em trechos pequenos e relevantes; um arquivo inteiro dilui o match semântico.
2. **Embedding** é um vetor que captura significado; o retrieve compara o vetor da pergunta com os vetores dos chunks.
3. **`mock_graph`** manda a pergunta direto ao LLM; **`rag_graph`** busca na apostila antes de gerar.
4. Após `retrieve`, o estado ganha `documents`; `generate` lê `documents` e adiciona `messages` com a resposta.
5. **`MessagesState`** permite modo Chat no Studio — o grafo lê a última `HumanMessage` como pergunta.
6. **MMR** (Maximal Marginal Relevance) equilibra relevância e diversidade — evita 6 trechos quase iguais.
7. `retrieve` retorna lista vazia; `generate` responde pedindo para rodar `step3_index.py`.
8. Mesma lógica RAG; `step5` é script sequencial, `rag_graph` usa nós LangGraph e estado compartilhado.

</details>

---

## Pré-requisitos

- Python 3.11+
- Conta em [OpenRouter](https://openrouter.ai/)
- Conta em [LangSmith](https://smith.langchain.com/) (opcional, para traces e Studio)

## Instalação

```bash
cd pos-ia
python -m venv .venv
source .venv/bin/activate   # Linux/WSL
pip install -r requirements.txt
```

## Configuração

```bash
cp .env.example .env
```

Edite o `.env`:

```bash
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_MODEL=openai/gpt-4o-mini

LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=pos-ia-mock-graph
```

## Tutorial passo a passo

Execute na pasta `langchain/`:

```bash
cd langchain

python step1_load.py
python step2_chunk.py
python step3_index.py
python step4_retrieve.py
python step5_generate.py "O que é LangGraph?"
python rag_graph.py "O que são reducers no LangGraph?"
```

> Rode `python step3_index.py` sempre que editar arquivos em `data/`.

## LangSmith Studio

Na raiz do projeto:

```bash
langgraph dev
```

Abra no navegador do **Windows** (WSL não abre sozinho):

```
https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

### Como perguntar no Studio

1. Selecione `rag_graph`
2. **New thread** (sempre em conversa nova)
3. Modo **Chat**
4. Digite a pergunta e envie

Exemplos de perguntas:

```
O que é LangGraph?
O que são reducers no LangGraph?
Quais são os conceitos fundamentais do LangGraph?
```

> Evite clicar em **Run** no modo Graph com input vazio.

## Comandos úteis

```bash
# LLM simples (sem RAG)
python langchain/mock_graph.py "sua pergunta"

# RAG no terminal
python langchain/rag_graph.py "sua pergunta"

# Reindexar apostila
cd langchain && python step3_index.py
```

## Problemas comuns

| Problema | Solução |
|----------|---------|
| `Não encontrei na apostila` | Rode `step3_index.py` + **New thread** no Studio |
| Resposta usa só 1 trecho | Prompt já pede síntese; reindexe e use pergunta mais específica |
| `No module named 'rag_setup'` | Rode `langgraph dev` na raiz `pos-ia/` |
| `SyntaxError` no grafo | Verifique `rag_graph.py` (imports em linhas separadas) |
| Input vazio no Studio | Modo **Chat**, digite antes de enviar |
| Studio não abre no WSL | Cole a URL manualmente no browser do Windows |
| `chroma_db` desatualizado | `step3_index.py` apaga e recria o índice automaticamente |

## Referências

- [LangGraph docs](https://docs.langchain.com/oss/python/langgraph/overview)
- [OpenRouter models](https://openrouter.ai/models)
- [LangSmith Studio](https://docs.langchain.com/langsmith/studio)
