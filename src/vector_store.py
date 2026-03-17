import uuid
import chromadb

class VectorStore:
    """ChromaDB-backed persistent vector store."""

    def __init__(self, collection_name: str = "rag_collection", persist_dir: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(collection_name)
        print(f"Vector store ready: collection='{collection_name}', path='{persist_dir}'")

    def add(self, texts: list[str], embeddings: list[list[float]]) -> None:
        """Add documents and their embeddings to the store."""
        ids = [str(uuid.uuid4()) for _ in texts]
        self.collection.add(ids=ids, documents=texts, embeddings=embeddings)
        print(f"Added {len(texts)} documents to vector store.")

    def search(self, query_embedding: list[float], k: int = 3) -> dict:
        """Search for the top-k most similar documents."""
        return self.collection.query(query_embeddings=[query_embedding], n_results=k)

    def count(self) -> int:
        """Return the number of documents in the collection."""
        return self.collection.count()

    def reset(self) -> None:
        """Delete all documents from the collection."""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(self.collection.name)
        print("Vector store reset.")