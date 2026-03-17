from langchain_text_splitters import RecursiveCharacterTextSplitter

class TextSplitter:
    """Splits documents into smaller chunks for embedding."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

    def split(self, documents: list) -> list:
        """Split documents into chunks."""
        chunks = self.splitter.split_documents(documents)
        print(f"Split into {len(chunks)} chunks.")
        return chunks