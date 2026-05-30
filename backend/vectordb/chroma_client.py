"""
Financial RAG Platform — ChromaDB Client

Manages persistent ChromaDB vector storage for financial documents.
Supports insert, update, delete, and similarity search operations.
"""

from __future__ import annotations

from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.config import get_settings
from backend.logging_config import get_logger

logger = get_logger(__name__)


class ChromaDBClient:
    """
    Persistent ChromaDB client for financial document storage.

    Manages a single collection ('financial_docs' by default) with
    support for CRUD operations and similarity search.
    """

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        self.settings = get_settings()
        self.persist_directory = persist_directory or self.settings.chroma_db_path
        self.collection_name = collection_name or self.settings.chroma_collection

        logger.info(
            f"Initializing ChromaDB: path={self.persist_directory}, "
            f"collection={self.collection_name}"
        )

        # Initialize persistent client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(
                anonymized_telemetry=False,
            ),
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},  # Cosine similarity
        )

        logger.info(
            f"ChromaDB ready: {self.collection.count()} existing documents "
            f"in collection '{self.collection_name}'"
        )

    def insert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """
        Insert documents with embeddings into the collection.

        Args:
            ids: Unique identifiers for each document chunk.
            embeddings: Embedding vectors for each chunk.
            documents: Text content of each chunk.
            metadatas: Metadata dictionaries for each chunk.
        """
        if not ids:
            logger.warning("No documents to insert")
            return

        # ChromaDB metadata values must be str, int, float, or bool
        sanitized_metadatas = [self._sanitize_metadata(m) for m in metadatas]

        # Insert in batches to avoid memory issues
        batch_size = 500
        for i in range(0, len(ids), batch_size):
            end = min(i + batch_size, len(ids))
            self.collection.add(
                ids=ids[i:end],
                embeddings=embeddings[i:end],
                documents=documents[i:end],
                metadatas=sanitized_metadatas[i:end],
            )

        logger.info(
            f"Inserted {len(ids)} chunks into ChromaDB",
            extra={"num_chunks": len(ids)},
        )

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 50,
        where: Optional[dict] = None,
    ) -> dict[str, Any]:
        """
        Search for similar documents using embedding similarity.

        Args:
            query_embedding: Query embedding vector.
            n_results: Number of results to return.
            where: Optional metadata filter.

        Returns:
            Dictionary with ids, documents, metadatas, and distances.
        """
        query_params: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, self.collection.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }

        if where:
            query_params["where"] = where

        results = self.collection.query(**query_params)

        num_results = len(results["ids"][0]) if results["ids"] else 0
        logger.debug(f"ChromaDB search returned {num_results} results")

        return {
            "ids": results["ids"][0] if results["ids"] else [],
            "documents": results["documents"][0] if results["documents"] else [],
            "metadatas": results["metadatas"][0] if results["metadatas"] else [],
            "distances": results["distances"][0] if results["distances"] else [],
        }

    def get_all_documents(self) -> dict[str, Any]:
        """Retrieve all documents in the collection."""
        if self.collection.count() == 0:
            return {"ids": [], "documents": [], "metadatas": []}

        results = self.collection.get(
            include=["documents", "metadatas"],
        )
        return results

    def get_documents_by_doc_id(self, document_id: str) -> dict[str, Any]:
        """
        Retrieve all chunks belonging to a specific document.

        Args:
            document_id: The document_id to filter by.

        Returns:
            Dictionary with matching chunk data.
        """
        if self.collection.count() == 0:
            return {"ids": [], "documents": [], "metadatas": []}

        results = self.collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
        return results

    def delete_by_doc_id(self, document_id: str) -> int:
        """
        Delete all chunks belonging to a specific document.

        Args:
            document_id: The document_id to delete.

        Returns:
            Number of chunks deleted.
        """
        # First, get the chunks to count them
        existing = self.get_documents_by_doc_id(document_id)
        num_chunks = len(existing["ids"])

        if num_chunks == 0:
            logger.warning(f"No chunks found for document_id: {document_id}")
            return 0

        # Delete by IDs
        self.collection.delete(ids=existing["ids"])

        logger.info(
            f"Deleted {num_chunks} chunks for document_id: {document_id}",
            extra={"document_id": document_id, "chunks_removed": num_chunks},
        )
        return num_chunks

    def delete_by_ids(self, ids: list[str]) -> None:
        """Delete specific chunks by their IDs."""
        if not ids:
            return
        self.collection.delete(ids=ids)
        logger.info(f"Deleted {len(ids)} chunks by ID")

    def get_unique_documents(self) -> list[dict[str, Any]]:
        """
        Get a list of unique documents (by document_id) in the collection.

        Returns:
            List of dictionaries with document info (id, filename, chunk count).
        """
        all_data = self.get_all_documents()

        if not all_data["metadatas"]:
            return []

        # Group by document_id
        doc_map: dict[str, dict[str, Any]] = {}
        for metadata in all_data["metadatas"]:
            doc_id = metadata.get("document_id", "unknown")
            if doc_id not in doc_map:
                doc_map[doc_id] = {
                    "document_id": doc_id,
                    "filename": metadata.get("source_file", "unknown"),
                    "num_chunks": 0,
                    "upload_date": metadata.get("upload_date", "unknown"),
                }
            doc_map[doc_id]["num_chunks"] += 1

        return list(doc_map.values())

    def count(self) -> int:
        """Return the total number of chunks in the collection."""
        return self.collection.count()

    def reset_collection(self) -> None:
        """Delete and recreate the collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Collection '{self.collection_name}' reset")

    def health_check(self) -> bool:
        """Check if ChromaDB is healthy."""
        try:
            self.collection.count()
            return True
        except Exception as e:
            logger.error(f"ChromaDB health check failed: {e}")
            return False

    @staticmethod
    def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        """
        Sanitize metadata values for ChromaDB compatibility.

        ChromaDB only accepts str, int, float, or bool values.
        """
        sanitized = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif value is None:
                sanitized[key] = ""
            else:
                sanitized[key] = str(value)
        return sanitized
