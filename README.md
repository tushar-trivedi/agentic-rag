# Agentic RAG

An **Agentic Retrieval-Augmented Generation** pipeline built with LangGraph, LangChain, ChromaDB, and Ollama. Unlike traditional RAG where every query triggers retrieval, the LLM **decides when and whether** to retrieve from documents using tool calling.

## Traditional RAG vs Agentic RAG

```
Traditional RAG:   User → Retrieve → LLM → Answer

Agentic RAG:       User → LLM → Should I retrieve?
                               → Yes: Tool Call → Retrieve → LLM → Maybe retrieve again
                               → No: Answer directly
```

## Architecture

```
                    ┌─────────────┐
                    │   START     │
                    └──────┬──────┘
                           │
                           ▼
                    ┌─────────────┐
                    │   LLM Node  │◀────┐
                    └──────┬──────┘     │
                           │            │
                    ┌──────▼──────┐     │
                    │ Tool calls? │     │
                    │ (max iter   │     │
                    │  guard)     │     │
                    └──┬──────┬───┘     │
                    No │      │ Yes     │
                       ▼      ▼         │
                    ┌────┐ ┌──────┐     │
                    │END │ │Tools │─────┘
                    └────┘ └──────┘
```

**Nodes:**
- **LLM Node** — Receives messages, generates a response (may include tool calls)
- **Tools Node** — Executes the retriever tool when the LLM requests it

**Edges:**
- **Conditional Edge** — Routes to Tools if LLM made a tool call, to END if not
- **Tools → LLM** — After retrieval, the LLM processes the context and decides next step

## Project Structure

```
agentic-rag/
├── main.py                 # Entry point (ingest / chat)
├── config.py               # All configurable values
├── src/
│   ├── __init__.py
│   ├── document_loader.py  # DocumentLoader — loads files from data/
│   ├── text_splitter.py    # TextSplitter — chunks documents
│   ├── embedding.py        # EmbeddingModel — HuggingFace embeddings
│   ├── vector_store.py     # VectorStore — ChromaDB wrapper
│   ├── state.py            # AgentState — TypedDict shared across nodes
│   ├── retriever_tool.py   # Retriever tool the LLM can call
│   └── agent.py            # RAGAgent — LangGraph StateGraph
├── data/                   # Place your documents here
│   └── Metamorphosis.pdf
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

## Prerequisites

- **Python 3.13+**
- **Ollama** installed, running, and a model pulled:
  ```bash
  # Download Ollama: https://ollama.com/download

  # Start the Ollama server (keep this running in a separate terminal)
  ollama serve

  # Pull the LLM model
  ollama pull qwen2.5:7b
  ```
  > **Note:** `ollama serve` must be running before you use the pipeline. If you get a `Connection refused` error, it means Ollama is not running.

## Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/agentic-rag.git
cd agentic-rag

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Add Documents

Place your PDF, TXT, or Markdown files in the `data/` directory.

### 2. Run

```bash
python main.py
```

On first run, it automatically ingests documents from `data/`, then starts an interactive chat loop. The agent decides when to retrieve from documents.

```
Question: What is Metamorphosis about?

Thinking...

Answer:
Metamorphosis by Franz Kafka tells the story of Gregor Samsa...

Question: What is 2 + 2?

Thinking...

Answer:
4
```

The first question triggers document retrieval. The second does not — the LLM answers directly without calling the retriever tool.

Type `exit` to quit.

### Re-ingest Documents

```bash
python main.py ingest
```

## Components

| Class / Function | File | Responsibility |
|---|---|---|
| `DocumentLoader` | `src/document_loader.py` | Loads PDF, TXT, MD files from a directory |
| `TextSplitter` | `src/text_splitter.py` | Chunks documents using recursive character splitting |
| `EmbeddingModel` | `src/embedding.py` | Generates embeddings via HuggingFace models |
| `VectorStore` | `src/vector_store.py` | Stores and retrieves vectors using ChromaDB |
| `AgentState` | `src/state.py` | TypedDict defining shared state across graph nodes |
| `create_retriever_tool` | `src/retriever_tool.py` | Creates a tool the LLM can call to search documents |
| `RAGAgent` | `src/agent.py` | LangGraph StateGraph with LLM node, tool node, and conditional routing |

## Configuration

All settings are centralized in `config.py`:

```python
# config.py
DATA_DIR = "./data"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "mixedbread-ai/mxbai-embed-large-v1"
COLLECTION_NAME = "rag_collection"
PERSIST_DIR = "./chroma_db"
LLM_MODEL = "qwen2.5:7b"
LLM_TEMPERATURE = 0.7
MAX_ITERATIONS = 5   # Max tool calls per question (prevents infinite loops)
```

## Tech Stack

- **LangGraph** — agent graph with nodes, conditional edges, and state management
- **LangChain** — document loading, text splitting, tool calling, LLM integration
- **ChromaDB** — persistent vector database
- **HuggingFace** — embedding model (`mixedbread-ai/mxbai-embed-large-v1`)
- **Ollama** — local LLM inference (`qwen2.5:7b`)

## Model Requirements

Agentic RAG requires an LLM that supports **native tool calling** (structured function calls). Not all Ollama models handle this well. Recommended models:

| Model | Size | Tool Calling |
|---|---|---|
| `qwen2.5:7b` | ~4.7 GB | ✅ Good (default) |
| `qwen2.5:14b` | ~9 GB | ✅ Very good |
| `llama3.1:70b` | ~40 GB | ✅ Excellent |
| `llama3.1:8b` | ~4.7 GB | ⚠️ Inconsistent — may hallucinate fake tools |

> **Tip:** If the LLM outputs raw JSON instead of answering, try a different model. Change `LLM_MODEL` in `config.py`.

## Notes

- On first run, the HuggingFace embedding model (~1.3 GB) will be downloaded automatically. You may see a warning:
  ```
  Warning: You are sending unauthenticated requests to the HF Hub.
  ```
  This is harmless. To suppress it, set a [HuggingFace token](https://huggingface.co/settings/tokens):
  ```bash
  export HF_TOKEN=your_token_here
  ```

## Design Choices

| Decision | Why |
|---|---|
| **Agentic over traditional RAG** | The LLM decides when retrieval is needed. Not every query requires document context (e.g., math, general knowledge). This reduces unnecessary latency and noise. |
| **LangGraph StateGraph** | Provides explicit control over the agent loop — nodes, edges, conditional routing. More transparent and debuggable than implicit agent abstractions. |
| **Tool calling** | The LLM generates structured tool calls rather than raw text. The framework parses and executes them, enabling reliable multi-step reasoning. |
| **Max iteration guard** | Prevents infinite tool-calling loops. After `MAX_ITERATIONS` tool calls, the agent stops retrieving and answers with what it has. |
| **Shared state (TypedDict)** | `AgentState` with message history lets all nodes read and write to the same conversation. The `add_messages` reducer appends messages instead of replacing. |
| **Reusable components** | DocumentLoader, TextSplitter, EmbeddingModel, and VectorStore are identical to the traditional RAG repo — proving the class-based design is truly swappable. |
| **ChromaDB** | Lightweight, persistent, no server setup. Ideal for local development. |
| **Ollama (local LLM)** | Fully offline, no API keys, data stays private. Supports tool calling with compatible models. |