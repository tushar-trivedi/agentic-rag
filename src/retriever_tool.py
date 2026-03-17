from langchain_core.tools import tool
from src.vector_store import VectorStore
from src.embedding import EmbeddingModel

def create_retriever_tool(vector_store: VectorStore, embedder: EmbeddingModel, k: int = 3):
    """Create a retriever tool that the LLM can call to search documents."""

    @tool
    def retrieve(query: str) -> str:
        """Search the document store for relevant context. Use this tool when the
        question requires information from the ingested documents."""
        query_embedding = embedder.embed_query(query)
        results = vector_store.search(query_embedding, k=k)
        documents = results["documents"][0]
        return "\n\n".join(documents)

    return retrieve