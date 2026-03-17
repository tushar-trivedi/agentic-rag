# ===== Configuration =====
# All configurable values in one place.
# Edit these to customize the pipeline.

# Data
DATA_DIR = "./data"

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Embedding
EMBEDDING_MODEL = "mixedbread-ai/mxbai-embed-large-v1"

# Vector Store (ChromaDB)
COLLECTION_NAME = "rag_collection"
PERSIST_DIR = "./chroma_db"

# LLM (Ollama)
LLM_MODEL = "qwen2.5:7b"
LLM_TEMPERATURE = 0.7

# Agent
MAX_ITERATIONS = 5  # Max tool calls per question (prevents infinite loops)