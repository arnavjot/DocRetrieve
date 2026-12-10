import os
import re
from typing import Callable, Dict, List, Optional, Set

# Chroma's anonymized telemetry is off unless the environment turns it on.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from services.embeddings import EMBED_BATCH, load_embeddings
from services.retriever import (HybridRetriever, LangChainRetriever, SearchResult,
                                configured_cutoff, configured_mode)

class VectorStoreService:
    def __init__(self, retrieval_mode: Optional[str] = None):
        self.embeddings, self.embedding_model = load_embeddings()
        # One collection per embedding model, e.g. documents-gemini-embedding-001:
        # vectors from different models can't share an index, so switching
        # EMBEDDING_MODEL uses (or starts) that model's own collection.
        name = re.sub(r"[^A-Za-z0-9._-]", "-", self.embedding_model.split("/")[-1])
        self.vectorstore = Chroma(
            persist_directory=os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/vectorstore"),
            embedding_function=self.embeddings,
            collection_name=f"documents-{name}"
        )
        # RETRIEVAL_MODE and RELEVANCE_CUTOFF are read once, like EMBEDDING_MODEL
        # (services/retriever.py).
        self.retrieval_mode = retrieval_mode or configured_mode()
        self.relevance_cutoff = configured_cutoff(self.retrieval_mode, self.embedding_model)
        self.retriever = HybridRetriever(self.vectorstore, self.embeddings,
                                         mode=self.retrieval_mode, cutoff=self.relevance_cutoff)

    def _changed(self) -> None:
        """Chunks were added or removed: the BM25 index rebuilds on the next search."""
        retriever = getattr(self, "retriever", None)
        if retriever is not None:
            retriever.invalidate()
    
    def add_documents(self, documents: List[Document], source: str,
                      on_progress: Optional[Callable[[int, int], None]] = None) -> None:
        """Index a document's chunks, replacing any previously indexed version.

        Chunks are embedded in batches so on_progress(done, total) can report
        progress; if any batch fails, the batches already added are removed.
        """
        for doc in documents:
            doc.metadata["source"] = source

        # Old chunks go only after the new ones are in, so a failed
        # re-index leaves the previous version searchable.
        old_ids = self.vectorstore.get(where={"source": source})["ids"]
        added: List[str] = []
        try:
            for i in range(0, len(documents), EMBED_BATCH):
                added += self.vectorstore.add_documents(documents[i:i + EMBED_BATCH])
                if on_progress:
                    on_progress(min(i + EMBED_BATCH, len(documents)), len(documents))
        except Exception:
            if added:
                self.vectorstore.delete(ids=added)
            raise
        if old_ids:
            self.vectorstore.delete(ids=old_ids)
        self.vectorstore.persist()
        self._changed()
    
    def indexed_sources(self) -> Set[str]:
        """Names of the documents that have chunks in this model's collection"""
        return {m["source"] for m in self.vectorstore.get(include=["metadatas"])["metadatas"]}

    def search(self, query: str, k: int = 4, filter: Optional[Dict] = None) -> SearchResult:
        """Top-k chunks in the configured retrieval mode (filter: e.g. {"source": "a.pdf"})"""
        return self.retriever.search(query, k=k, filter=filter)

    def get_retriever(self, k: int = 4):
        """Get a LangChain retriever for querying, in the configured retrieval mode"""
        return LangChainRetriever(hybrid=self.retriever, k=k)
    
    def delete_document(self, source: str):
        """Delete a document's chunks"""
        ids = self.vectorstore.get(where={"source": source})["ids"]
        if ids:
            self.vectorstore.delete(ids=ids)
            self.vectorstore.persist()
            self._changed()
