"""Offline end-to-end check: real PDF -> PyMuPDF -> chunks -> FAISS -> retrieval -> (fake LLM) -> citations.

Uses a deterministic bag-of-words embedding and a fake LLM so it needs no internet or API key.
Run:  python test_pipeline.py
"""
import hashlib
import math
import os
import sys

import pymupdf
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pdf_processor import PDFProcessingError, process_pdf  # noqa: E402
from rag_chain import NOT_FOUND, RAGChatbot, RAGError  # noqa: E402
from vector_store import VectorStoreManager  # noqa: E402


class HashEmbeddings(Embeddings):
    """Unit-normalised hashed bag-of-words vectors (stand-in for Sentence Transformers)."""
    DIM = 512

    def _vec(self, text):
        v = [0.0] * self.DIM
        for w in "".join(c.lower() if c.isalnum() else " " for c in text).split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    """Echoes a citation for excerpt [1]; condenses follow-ups by appending the topic."""
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        system = messages[0].content
        if system.startswith("Rewrite"):
            return AIMessage(content="What is the capital of Freedonia and who founded it?")
        return AIMessage(content="The capital of Freedonia is Fredville [1].")


def make_pdf(pages):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def main():
    pdf_a = make_pdf(["Introduction to geography.\nFreedonia is a small country in Europe.",
                      "The capital of Freedonia is Fredville. It was founded in 1802 by Rufus T. Firefly."])
    pdf_b = make_pdf(["Cooking guide. To bake bread you need flour, water, yeast and salt."])

    a = process_pdf(pdf_a, "geo.pdf")
    b = process_pdf(pdf_b, "cooking.pdf")
    assert a.num_pages == 2 and {c.metadata["page"] for c in a.chunks} == {1, 2}
    print(f"[ok] extraction/chunking: geo.pdf -> {len(a.chunks)} chunks, cooking.pdf -> {len(b.chunks)} chunks")

    for bad, label in [(b"this is not a pdf", "invalid"), (b"", "empty"), (make_pdf([""]), "blank")]:
        try:
            process_pdf(bad, "bad.pdf")
            raise SystemExit(f"[FAIL] {label} PDF accepted")
        except PDFProcessingError as exc:
            print(f"[ok] {label} PDF rejected: {exc}")

    mgr = VectorStoreManager(HashEmbeddings())
    mgr.add_pdf(a)
    mgr.add_pdf(b)
    hits = mgr.search("What is the capital of Freedonia?")
    top_doc, top_score = hits[0]
    assert (top_doc.metadata["source"], top_doc.metadata["page"]) == ("geo.pdf", 2), top_doc.metadata
    print(f"[ok] retrieval: top hit = {top_doc.metadata['source']} p.{top_doc.metadata['page']} (cos={top_score:.2f})")

    llm = FakeLLM()
    bot = RAGChatbot(mgr, llm)
    res = bot.ask("What is the capital of Freedonia?")
    assert res.sources and res.sources[0].filename == "geo.pdf" and res.sources[0].page == 2
    assert "[1]" in res.answer
    print(f"[ok] answer + citation: {res.answer!r} -> {res.sources[0].filename}, page {res.sources[0].page}")

    n_before = len(llm.calls)
    res = bot.ask("quantum chromodynamics gluon", [])
    assert res.answer == NOT_FOUND and not res.sources and len(llm.calls) == n_before
    print("[ok] irrelevant question -> 'not found', LLM not called (no hallucination path)")

    res = bot.ask("Who founded it?", [("user", "What is the capital of Freedonia?"),
                                      ("assistant", "Fredville [1]")])
    assert "founded" in res.standalone_question
    print(f"[ok] follow-up rewritten to: {res.standalone_question!r}")

    mgr.remove_file(a.file_hash)
    assert all(d.metadata["source"] == "cooking.pdf" for d, _ in mgr.search("bake bread flour yeast"))
    assert not [d for d, _ in mgr.search("capital of Freedonia", min_relevance=0.5)]
    print("[ok] removing a PDF removes its chunks from the index")

    class BoomLLM:
        def invoke(self, m):
            import groq, httpx
            raise groq.AuthenticationError("bad key", response=httpx.Response(
                401, request=httpx.Request("POST", "https://api.groq.com")), body=None)

    try:
        RAGChatbot(mgr, BoomLLM()).ask("How do I bake bread with flour and yeast?")
        raise SystemExit("[FAIL] API error not raised")
    except RAGError as exc:
        print(f"[ok] API error handled: {exc}")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
