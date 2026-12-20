"""Embeddings + FAISS vector store with add / remove / search support."""
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import config
from pdf_processor import ProcessedPDF


def load_embeddings() -> Embeddings:
    """Load the Sentence Transformers model (downloaded once, then cached locally)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},  # required: scores below assume unit vectors
    )


class VectorStoreManager:
    def __init__(self, embeddings: Embeddings):
        self.embeddings = embeddings
        self.store: FAISS | None = None
        self._ids_by_file: dict[str, list[str]] = {}

    @property
    def has_documents(self) -> bool:
        return self.store is not None and bool(self._ids_by_file)

    def add_pdf(self, pdf: ProcessedPDF) -> None:
        if pdf.file_hash in self._ids_by_file:
            return
        ids = [c.metadata["chunk_id"] for c in pdf.chunks]
        if self.store is None:
            self.store = FAISS.from_documents(pdf.chunks, self.embeddings, ids=ids)
        else:
            self.store.add_documents(pdf.chunks, ids=ids)
        self._ids_by_file[pdf.file_hash] = ids

    def remove_file(self, file_hash: str) -> None:
        ids = self._ids_by_file.pop(file_hash, None)
        if not ids or self.store is None:
            return
        if not self._ids_by_file:
            self.store = None  # nothing left
        else:
            self.store.delete(ids)

    def clear(self) -> None:
        self.store = None
        self._ids_by_file.clear()

    def search(self, query: str, k: int = config.TOP_K,
               min_relevance: float = config.MIN_RELEVANCE) -> list[tuple[Document, float]]:
        """Semantic search. Returns (chunk, cosine_similarity) sorted best-first, filtered by threshold."""
        if not self.has_documents:
            return []
        results = self.store.similarity_search_with_score(query, k=k)
        scored = []
        for doc, squared_l2 in results:
            cosine = 1.0 - float(squared_l2) / 2.0  # valid for unit-normalised vectors
            if cosine >= min_relevance:
                scored.append((doc, cosine))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored
