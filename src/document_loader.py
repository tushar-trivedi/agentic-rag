from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader


class DocumentLoader:
    """Loads documents from a directory. Supports PDF and text files."""

    LOADER_MAP = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".md": TextLoader,
    }

    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir

    def load(self) -> list:
        """Load all supported documents from the data directory."""
        all_documents = []

        for ext, loader_cls in self.LOADER_MAP.items():
            loader = DirectoryLoader(
                self.data_dir,
                glob=f"**/*{ext}",
                loader_cls=loader_cls,
                silent_errors=True,
            )
            docs = loader.load()
            all_documents.extend(docs)

        if not all_documents:
            raise FileNotFoundError(
                f"No supported documents found in '{self.data_dir}'. "
                f"Supported formats: {list(self.LOADER_MAP.keys())}"
            )

        print(f"Loaded {len(all_documents)} pages from '{self.data_dir}'.")
        return all_documents