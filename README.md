# 🧠 LangGraph — Agents, Memory, Checkpoints & State

A complete guide to building stateful LLM workflows and multi-agent systems using **LangGraph**.

---

## 📋 Table of Contents

- [What is LangGraph?](#what-is-langgraph)
- [Core Concept: State](#core-concept-state)
- [Basic Graph: Nodes & Edges](#basic-graph-nodes--edges)
- [Parallel Execution with Annotated State](#parallel-execution-with-annotated-state)
- [Conditional Edges](#conditional-edges)
- [Memory & Checkpointing](#memory--checkpointing)
- [Human-in-the-Loop](#human-in-the-loop)
- [Key Concepts Summary](#key-concepts-summary)

---

## What is LangGraph?

LangGraph is a framework for building **stateful, multi-step LLM workflows** as directed graphs. Each node in the graph is a function that reads and updates a shared `State`, and edges define how execution flows between nodes.

---

## Core Concept: State

State is defined as a `TypedDict` — a typed dictionary that holds all data flowing through the graph.

```python
from typing import List, TypedDict

class State(TypedDict):
    nlist: List[str]
    num: int
```

Every node receives the current state and returns an updated version of it.

---

## Basic Graph: Nodes & Edges

Nodes are plain Python functions. Edges define the execution order.

```python
from langgraph.graph import END, START, StateGraph

def node_a(state: State) -> State:
    return {"nlist": state["nlist"], "num": state["num"]}

def node_b(state: State) -> State:
    return {"nlist": state["nlist"], "num": state["num"] + 10000}

builder = StateGraph(State)
builder.add_node("a", node_a)
builder.add_node("b", node_b)

builder.add_edge(START, "a")
builder.add_edge("a", "b")
builder.add_edge("b", END)

graph = builder.compile()
```

### Running the graph

```python
initial_state = State(nlist=["Hello!"], num=12)
result = graph.invoke(initial_state)
# → {'nlist': ['Hello!'], 'num': 10012}
```

---

## Parallel Execution with Annotated State

### What is `Annotated`?

`Annotated` adds **extra metadata** to a type. In LangGraph, it tells the framework **how to merge updates** to a field when multiple nodes write to it simultaneously.

```python
from typing import Annotated
import operator

class State(TypedDict):
    nlist: Annotated[List[str], operator.add]
```

- `operator.add` on a list means **concatenate** — new values are appended, not overwritten.
- This is essential for **parallel branches** where multiple nodes update the same field.

### Parallel Graph Example

```
START → a → b → bb → d → END
              ↘ c → cc ↗
```

```python
builder.add_edge(START, "a")
builder.add_edge("a", "b")   # branch 1
builder.add_edge("a", "c")   # branch 2 (runs in parallel)
builder.add_edge("b", "bb")
builder.add_edge("c", "cc")
builder.add_edge("bb", "d")
builder.add_edge("cc", "d")
builder.add_edge("d", END)
```

### Output

```
Adding 'A' to ['Initial String:']
Adding 'B' to ['Initial String:', 'A']
Adding 'C' to ['Initial String:', 'A']          ← parallel
Adding 'BB' to ['Initial String:', 'A', 'B', 'C']
Adding 'CC' to ['Initial String:', 'A', 'B', 'C']  ← parallel
Adding 'D' to ['Initial String:', 'A', 'B', 'C', 'BB', 'CC']

Result: {'nlist': ['Initial String:', 'A', 'B', 'C', 'BB', 'CC', 'D']}
```

> All parallel branch results are **merged** into the list before the next sequential node runs.

---

## Conditional Edges

Conditional edges let you route execution dynamically based on the current state.

```python
from typing import Literal

def conditional_edge(state: State) -> Literal["b", "c", END]:
    select = state["nlist"][-1]
    if select == "b":
        return "b"
    elif select == "c":
        return "c"
    else:
        return END

builder.add_conditional_edges("a", conditional_edge)
```

- The routing function reads the state and **returns the name of the next node**.
- This enables dynamic branching — like an `if/else` at the graph level.

### Example Run

```python
user = input("enter b, c, or q: ")
input_state = State(nlist=[user])
graph.invoke(input_state)
# If user enters "q" → goes to END, result: {'nlist': ['q']}
```

---

## Memory & Checkpointing

LangGraph supports **persistent memory** so that state accumulates across multiple invocations.

### Setting Up Memory

```python
from langgraph.checkpoint.memory import InMemorySaver

memory = InMemorySaver()
config = {"configurable": {"thread_id": "22"}}

graph = builder.compile(checkpointer=memory)
```

| Memory Backend | Use Case |
|---|---|
| `InMemorySaver` | Development, testing, demos |
| PostgreSQL | Production systems |
| Redis | High-performance / distributed |
| SQLite | Lightweight production use |

### What `thread_id` Does

The `thread_id` in `config` enables:

- **Memory routing** — each thread maintains its own state history
- **Session separation** — different users/conversations stay isolated
- **Checkpoint tracking** — the graph can resume from any past state
- **User session management** — restart or replay any conversation

### Example: State Accumulates Across Turns

```python
while True:
    user = input("b, c, or q to quit: ")
    input_state = State(nlist=[user])
    result = graph.invoke(input_state, config)
    print(result)
    if result['nlist'][-1] == "q":
        break
```

```
b, c, or q to quit: s  → {'nlist': ['s']}
b, c, or q to quit: a  → {'nlist': ['s', 'a']}
b, c, or q to quit: m  → {'nlist': ['s', 'a', 'm']}
```

> Each invocation **appends** to the existing state because the checkpointer remembers the previous state for this `thread_id`.

---

## Human-in-the-Loop

LangGraph's `interrupt()` function **pauses graph execution** and waits for a human response before continuing.

### How It Works

```python
from langgraph.types import Command, interrupt
from typing import Literal

def node_a(state: State) -> Command[Literal["b", "c", END]]:
    select = state["nlist"][-1]

    if select == "b":
        next_node = "b"
    elif select == "c":
        next_node = "c"
    elif select == "q":
        next_node = END
    else:
        # Pause execution and ask a human what to do
        admin = interrupt(f"Unexpected input '{select}'")
        if admin == "continue":
            next_node = "b"
        else:
            next_node = END
            select = "q"

    return Command(
        update=State(nlist=[select]),
        goto=next_node
    )
```

### Handling the Interrupt in Your Loop

```python
result = graph.invoke(input_state, config)

if '__interrupt__' in result:
    msg = result['__interrupt__'][-1].value
    human = input(f"\n{msg}: ")

    # Resume the graph with the human's response
    result = graph.invoke(Command(resume=human), config)
```

### Key Objects

| Object | Purpose |
|---|---|
| `interrupt(msg)` | Pauses the graph and surfaces `msg` to the caller |
| `Command(update, goto)` | Updates state AND specifies the next node to go to |
| `Command(resume=value)` | Resumes a paused graph with a human-provided value |
| `__interrupt__` key | Present in result when the graph is paused |

### Example Run

```
b, c, or q to quit: aa
→ Graph pauses: "Unexpected input 'aa'"
→ Human responds: "continue"
→ Graph resumes → routes to node "b"
```

---

## Key Concepts Summary

| Concept | Description |
|---|---|
| `StateGraph` | The main graph object that holds nodes, edges, and state |
| `TypedDict` | Defines the shape of the shared state |
| `Annotated[T, operator.add]` | Merges parallel updates by concatenating |
| `add_edge` | Defines a fixed transition between two nodes |
| `add_conditional_edges` | Routes dynamically based on a function's return value |
| `InMemorySaver` | In-RAM checkpointer for development use |
| `thread_id` | Unique key to isolate and persist sessions |
| `interrupt()` | Pauses execution, waits for human input |
| `Command` | Returns both a state update and a routing decision from a node |

---

## Installation

```bash
pip install langgraph
```

For visualization:
```bash
pip install ipython
```

---

## Quick Start

```python
from langgraph.graph import END, START, StateGraph
from typing import TypedDict, List, Annotated
import operator

class State(TypedDict):
    nlist: Annotated[List[str], operator.add]

def my_node(state: State) -> State:
    return State(nlist=["processed"])

builder = StateGraph(State)
builder.add_node("process", my_node)
builder.add_edge(START, "process")
builder.add_edge("process", END)

graph = builder.compile()
graph.invoke(State(nlist=["input"]))
```
