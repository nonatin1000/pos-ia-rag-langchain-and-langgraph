# O que é LangGraph?

LangGraph é uma biblioteca da família LangChain para construir **aplicações com LLM como grafos de estado**. Em vez de encadear chamadas de forma linear (como em chains clássicas), você define **nós** (funções) e **arestas** (transições) que descrevem o fluxo de execução.

## Por que usar grafos?

Chains lineares funcionam bem para pipelines simples: entrada → processamento → saída. Porém, fluxos reais costumam ter:

- **Decisões condicionais** (ir para o nó A ou B conforme a resposta do modelo)
- **Loops** (tentar de novo, refinar, validar)
- **Estado compartilhado** entre etapas (mensagens, documentos recuperados, flags)
- **Human-in-the-loop** (pausar e esperar aprovação humana)

Grafos modelam isso de forma explícita e depurável.

## Conceitos fundamentais

### StateGraph

O ponto de entrada é `StateGraph`, que recebe um **schema de estado** (geralmente um `TypedDict` ou classe Pydantic). Cada nó recebe o estado atual e retorna **atualizações parciais** — não precisa devolver o estado inteiro.

```python
from langgraph.graph import StateGraph, START, END

builder = StateGraph(MeuEstado)
builder.add_node("meu_no", minha_funcao)
builder.add_edge(START, "meu_no")
builder.add_edge("meu_no", END)
graph = builder.compile()
```

### Nós (nodes)

Um nó é uma função Python com assinatura `(state) -> dict`. O retorno é mesclado no estado global. Exemplo típico: chamar o LLM, recuperar documentos, formatar prompt.

### Arestas (edges)

- **Aresta fixa**: `add_edge("no_a", "no_b")` — sempre vai de A para B.
- **Aresta condicional**: `add_conditional_edges("no_a", funcao_decisao, {"sim": "no_b", "nao": END})` — a função de decisão retorna a chave da próxima rota.

### START e END

`START` e `END` são nós especiais que marcam início e fim do grafo. Todo grafo precisa de pelo menos um caminho de `START` até `END`.

## MessagesState — o atalho mais comum

Para chatbots, LangGraph oferece `MessagesState`, um estado pré-definido com a chave `messages` (lista de mensagens LangChain). O reducer padrão **acumula** mensagens em vez de substituí-las — ideal para conversas multi-turno.

No projeto `pos-ia`, o arquivo `mock_graph.py` usa exatamente esse padrão:

1. Recebe `HumanMessage` com a pergunta do usuário
2. O nó `call_model` invoca o LLM (OpenRouter)
3. Retorna a resposta como nova mensagem na lista

## Compilação e execução

Depois de montar o grafo com `builder`, chame `compile()` para obter um objeto executável. Formas de rodar:

- `graph.invoke(input_dict)` — execução síncrona, retorna estado final
- `graph.stream(input_dict)` — streaming de atualizações parçais por nó
- `graph.ainvoke(...)` — versão assíncrona

## LangGraph vs LangChain Chains

| Aspecto | Chain (LCEL) | LangGraph |
|---------|--------------|-----------|
| Fluxo | Linear, pipe `\|` | Grafo com ramificações |
| Estado | Passado entre steps | Schema centralizado com reducers |
| Loops | Difícil | Nativo |
| Checkpointing | Limitado | Suporte a persistência de estado |
| Debug | Menos visível | Visualização do grafo, LangSmith |

LangGraph **não substitui** LangChain — ele usa `langchain-core` (mensagens, runnables, tools) por baixo.

## Checkpointing e memória

LangGraph suporta **checkpointers** que salvam o estado a cada passo. Isso permite:

- Retomar conversas interrompidas
- Implementar threads de chat com histórico
- Auditar cada transição de estado

Checkpointers comuns: `MemorySaver` (em memória), backends SQLite/Postgres para produção.

## Integração com este projeto

O arquivo `langgraph.json` registra o grafo `mock_graph` para o LangGraph CLI/API. O pipeline RAG futuro (`rag_graph.py`) combinará nós de **retrieval** (busca nos chunks) e **generation** (resposta do LLM) num único grafo — padrão conhecido como **Graph RAG**.

## Resumo em uma frase

**LangGraph é um orquestrador de fluxos de LLM baseado em grafos de estado, onde cada nó transforma o estado e as arestas definem a ordem e as decisões de execução.**


# Nonato Sales

**Estudando pós em IA, quero ficar bom em RAG, LangChain e LangGraph.**
