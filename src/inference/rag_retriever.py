"""Optional RAG system for context-aware generation."""

from pathlib import Path
from typing import List, Optional
import chromadb
from sentence_transformers import SentenceTransformer
from rich.console import Console

console = Console()


class RAGRetriever:
    """Retrieve similar personal writing samples for context."""

    def __init__(
        self,
        db_path: str = "data/vector_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        collection_name: str = "personal_writings"
    ):
        """
        Initialize RAG retriever.

        Args:
            db_path: Path to ChromaDB database
            embedding_model: Sentence transformer model name
            collection_name: Name of the collection
        """
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)

        # Initialize embedding model
        console.print(f"[cyan]Loading embedding model: {embedding_model}...[/cyan]")
        self.embedder = SentenceTransformer(embedding_model)

        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(path=str(self.db_path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Personal writing samples"}
        )

        console.print(f"[green]✓ RAG retriever ready ({self.collection.count()} documents)[/green]")

    def index_texts(self, texts: List[str], metadata: Optional[List[dict]] = None):
        """
        Index personal texts for retrieval.

        Args:
            texts: List of text samples
            metadata: Optional metadata for each text
        """
        if not texts:
            console.print("[yellow]No texts to index[/yellow]")
            return

        console.print(f"[cyan]Indexing {len(texts)} texts...[/cyan]")

        # Generate embeddings
        embeddings = self.embedder.encode(texts, show_progress_bar=True)

        # Create IDs and metadata
        ids = [f"doc_{i}" for i in range(len(texts))]
        if metadata is None:
            metadata = [{"source": f"text_{i}"} for i in range(len(texts))]

        # Add to collection
        self.collection.add(
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadata,
            ids=ids
        )

        console.print(f"[green]✓ Indexed {len(texts)} texts[/green]")

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        similarity_threshold: float = 0.7
    ) -> List[str]:
        """
        Retrieve similar texts for a query.

        Args:
            query: Query string
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score (0-1)

        Returns:
            List of similar text snippets
        """
        # Embed query
        query_embedding = self.embedder.encode([query])[0]

        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )

        # Filter by threshold (ChromaDB uses cosine distance, 0 = most similar)
        retrieved_texts = []
        if results['documents']:
            for doc, distance in zip(results['documents'][0], results['distances'][0]):
                # Convert distance to similarity (1 - distance for cosine)
                similarity = 1 - distance
                if similarity >= similarity_threshold:
                    retrieved_texts.append(doc)

        return retrieved_texts

    def format_context(self, query: str, top_k: int = 3) -> str:
        """
        Retrieve and format similar examples for prompt injection.

        Args:
            query: User's generation request
            top_k: Number of examples to retrieve

        Returns:
            Formatted context string
        """
        retrieved = self.retrieve(query, top_k)

        if not retrieved:
            return ""

        context_parts = ["Here are similar examples from my previous writing:\n"]
        for i, text in enumerate(retrieved, 1):
            # Truncate long texts
            snippet = text[:300] + "..." if len(text) > 300 else text
            context_parts.append(f"\nExample {i}:\n{snippet}\n")

        return '\n'.join(context_parts)

    def index_from_directory(self, processed_dir: Path):
        """
        Index all processed texts from a directory.

        Args:
            processed_dir: Directory with cleaned .txt files
        """
        processed_dir = Path(processed_dir)
        text_files = list(processed_dir.glob('*.txt'))

        texts = []
        metadata = []

        for file_path in text_files:
            if 'stats' in file_path.name:
                continue

            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read().strip()
                if text:
                    texts.append(text)
                    metadata.append({'source': file_path.name})

        if texts:
            self.index_texts(texts, metadata)
        else:
            console.print("[yellow]No texts found to index[/yellow]")


def main():
    """CLI for building RAG index."""
    import argparse

    parser = argparse.ArgumentParser(description="Build RAG index from processed texts")
    parser.add_argument("--input", type=str, default="data/processed", help="Processed texts directory")
    parser.add_argument("--db-path", type=str, default="data/vector_db", help="ChromaDB path")
    parser.add_argument("--test-query", type=str, help="Test query for retrieval")
    args = parser.parse_args()

    # Initialize retriever
    retriever = RAGRetriever(db_path=args.db_path)

    # Index texts
    retriever.index_from_directory(Path(args.input))

    # Test retrieval
    if args.test_query:
        console.print(f"\n[cyan]Testing retrieval for: {args.test_query}[/cyan]\n")
        context = retriever.format_context(args.test_query, top_k=3)
        console.print(context)


if __name__ == "__main__":
    main()
