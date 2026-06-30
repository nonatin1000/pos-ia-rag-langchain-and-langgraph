# Estado e Reducers no LangGraph

O **estado** é o coração de qualquer grafo LangGraph. É o objeto compartilhado que todos os nós leem e atualizam. Entender como o estado é definido, mesclado e reduzido é essencial para grafos que funcionam corretamente.

## Definindo o schema de estado

O estado é tipicamente um `TypedDict` ou uma dataclass com anotações de tipo:

```python
from typing import Annotated
from typing_extensions import TypedDict

class RAGState(TypedDict):
    question: str
    documents: list[str]
    answer: str
```

No projeto `pos-ia`, `rag_graph.py` esboça exatamente esse formato: pergunta do usuário, documentos recuperados e resposta final.

### Regra de ouro

Cada nó retorna um **dict parcial** com apenas as chaves que quer alterar. LangGraph faz o merge automaticamente. Se o nó retorna `{"answer": "..."}`, as outras chaves (`question`, `documents`) permanecem intactas.

## O que são reducers?

Quando **vários nós** escrevem na mesma chave — ou quando um nó adiciona itens em vez de substituir — você precisa de um **reducer**: uma função que define **como combinar** o valor antigo com o valor novo.

Sem reducer explícito, o comportamento padrão é **substituição**: o valor novo sobrescreve o antigo.

Com reducer, você controla a combinação: somar, concatenar, fazer merge de dicts, etc.

## Annotated + reducer

A forma idiomática é usar `Annotated` no TypedDict:

```python
from typing import Annotated
import operator

class Estado(TypedDict):
    contador: Annotated[int, operator.add]
    tags: Annotated[list[str], operator.add]
```

### Reducers comuns

| Reducer | Efeito | Uso típico |
|---------|--------|------------|
| `operator.add` | Soma números ou concatena listas/strings | Acumular mensagens, contadores, logs |
| Função customizada | Lógica própria de merge | Deduplicar IDs, merge profundo de dicts |

## MessagesState e o reducer de mensagens

`MessagesState` já vem com reducer configurado para `messages`:

```python
from langgraph.graph import MessagesState

# Equivalente conceitual:
# messages: Annotated[list, add_messages]
```

A função `add_messages` do LangGraph:

- **Acumula** novas mensagens na lista existente
- Trata **atualizações por ID** (substituir mensagem com mesmo id em vez de duplicar)
- Suporta mensagens de remoção (`RemoveMessage`)

Por isso, no `mock_graph.py`, o nó retorna `{"messages": [response]}` e a resposta do LLM é **adicionada** ao histórico, não substitui a pergunta do usuário.

## Exemplo prático: estado RAG

Um grafo RAG típico tem este fluxo de estado:

```
Entrada:  { question: "O que é LangGraph?" }
          ↓ nó retrieve
Parcial:  { documents: ["chunk1...", "chunk2..."] }
          ↓ nó generate
Saída:    { question: "...", documents: [...], answer: "LangGraph é..." }
```

Cada nó só escreve na chave que lhe compete. A pergunta entra no início e nunca é alterada.

### documents: substituir ou acumular?

Para RAG simples, **substituir** a lista de documentos a cada retrieval faz sentido — você quer os chunks mais relevantes da query atual.

Para agentes com múltiplas buscas, pode fazer sentido **acumular** com `operator.add` e depois deduplicar.

## Estado vs memória de conversa

Não confunda:

- **Estado do grafo**: vive durante uma execução (`invoke`). Pode ser persistido com checkpointer entre execuções da mesma thread.
- **Memória do LLM**: o que o modelo "vê" no contexto (tokens). Você controla isso montando `messages` ou o prompt final.

O reducer de mensagens gerencia o **estado**; você ainda decide quantas mensagens incluir no prompt para caber na janela de contexto.

## Erros comuns

### 1. Esquecer o reducer em listas acumulativas

```python
# ERRADO — cada nó sobrescreve a lista anterior
class Estado(TypedDict):
    logs: list[str]

# CERTO — listas se acumulam
class Estado(TypedDict):
    logs: Annotated[list[str], operator.add]
```

### 2. Retornar estado completo desnecessariamente

Nós devem retornar só o que mudou. Retornar tudo funciona, mas dificulta composição e pode causar bugs com reducers.

### 3. Tipos inconsistentes

Se um nó retorna `documents: "string"` e outro espera `list[str]`, o grafo quebra silenciosamente ou em runtime. Mantenha tipos estritos.

## Checkpointer e estado persistente

Com um checkpointer (ex.: `MemorySaver`), cada `invoke` com o mesmo `thread_id` **recupera o estado anterior** e continua de onde parou. Os reducers continuam valendo — novas mensagens se acumulam ao histórico persistido.

```python
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

graph.invoke(
    {"messages": [HumanMessage("Olá")]},
    config={"configurable": {"thread_id": "sessao-1"}},
)
```

## Relação com o pipeline RAG deste projeto

Os steps `step1_load` a `step4_retrieve` ainda **não usam LangGraph** — são scripts LangChain isolados. A ideia é evoluir para um grafo onde:

- **Estado** carrega `question`, `documents` e `answer`
- **Nó retrieve** preenche `documents` via Chroma retriever
- **Nó generate** lê `question` + `documents` e preenche `answer`

Os reducers entram quando você adicionar conversas multi-turno ("explique mais sobre o segundo ponto") — aí `messages` com `add_messages` complementa o estado RAG.

## Resumo

- **Estado** = dados compartilhados entre nós, definidos por schema tipado.
- **Reducer** = regra de merge quando a mesma chave é atualizada mais de uma vez.
- **Padrão default** = substituir; use `Annotated[..., reducer]` para acumular.
- **MessagesState** = atalho pronto para chat com histórico de mensagens.
