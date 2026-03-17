from langchain_huggingface import HuggingFaceEmbeddings

class EmbeddingModel:
    """Wrapper around HuggingFace embedding models."""

    def __init__(self, model_name: str = "mixedbread-ai/mxbai-embed-large-v1"):
        self.model = HuggingFaceEmbeddings(model_name=model_name)
        print(f"Embedding model loaded: {model_name}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of text strings."""
        return self.model.embed_documents(texts)

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return self.model.embed_query(query)