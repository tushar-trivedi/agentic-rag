import sys
from config import (
    DATA_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    COLLECTION_NAME,
    PERSIST_DIR,
)
from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter
from src.embedding import EmbeddingModel
from src.vector_store import VectorStore
from src.agent import RAGAgent

def ingest(embedder: EmbeddingModel, store: VectorStore) -> None:
    """Load documents, chunk, embed, and store in the vector database."""
    loader = DocumentLoader(data_dir=DATA_DIR)
    splitter = TextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    documents = loader.load()
    chunks = splitter.split(documents)
    texts = [chunk.page_content for chunk in chunks]

    print("Creating embeddings...")
    embeddings = embedder.embed_documents(texts)
    store.add(texts, embeddings)
    print(f"Ingestion complete. {store.count()} documents in vector store.")

def main():
    embedder = EmbeddingModel(model_name=EMBEDDING_MODEL)
    store = VectorStore(collection_name=COLLECTION_NAME, persist_dir=PERSIST_DIR)

    # Explicit ingest command: python main.py ingest
    if len(sys.argv) > 1 and sys.argv[1] == "ingest":
        ingest(embedder, store)
        return

    # Auto-ingest if vector store is empty
    if store.count() == 0:
        print("Vector store is empty. Ingesting documents from data/ ...")
        ingest(embedder, store)

    # Build the agent
    agent = RAGAgent(vector_store=store, embedder=embedder)

    print(f"\nVector store has {store.count()} documents.")
    print("Agent ready. The LLM will decide when to retrieve from documents.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if question.lower() == "exit":
            break
        if not question:
            continue

        print("\nThinking...\n")
        answer = agent.chat(question)
        print(f"Answer:\n{answer}\n")

if __name__ == "__main__":
    main()