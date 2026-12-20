"""PDF text extraction (PyMuPDF) and chunking (LangChain). Page numbers are preserved per chunk."""
import hashlib
import re
from dataclasses import dataclass

import pymupdf  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


class PDFProcessingError(Exception):
    """Raised with a user-friendly message when a PDF cannot be used."""


@dataclass
class ProcessedPDF:
    filename: str
    file_hash: str
    num_pages: int
    chunks: list[Document]


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(data: bytes, filename: str) -> tuple[list[tuple[int, str]], int]:
    """Return ([(page_number, text), ...], total_pages). Page numbers are 1-based."""
    if not data:
        raise PDFProcessingError(f"'{filename}' is empty.")
    if len(data) > config.MAX_PDF_MB * 1024 * 1024:
        raise PDFProcessingError(f"'{filename}' is larger than {config.MAX_PDF_MB} MB.")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupted / not a PDF
        raise PDFProcessingError(f"'{filename}' is not a valid PDF file ({exc}).") from exc

    try:
        if doc.needs_pass:
            raise PDFProcessingError(f"'{filename}' is password-protected and cannot be read.")
        pages = []
        for index in range(doc.page_count):
            try:
                text = _clean(doc[index].get_text("text", sort=True))
            except Exception:
                text = ""
            if text:
                pages.append((index + 1, text))
        total = doc.page_count
    finally:
        doc.close()

    if not pages:
        raise PDFProcessingError(
            f"No extractable text found in '{filename}'. It may be a scanned/image-only PDF "
            "(OCR is not supported)."
        )
    return pages, total


def process_pdf(data: bytes, filename: str) -> ProcessedPDF:
    """Extract text page by page and split it into chunks carrying filename + page metadata."""
    pages, total = extract_pages(data, filename)
    fhash = file_hash(data)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Document] = []
    for page_number, text in pages:
        for piece in splitter.split_text(text):
            chunks.append(
                Document(
                    page_content=piece,
                    metadata={
                        "source": filename,
                        "page": page_number,
                        "file_hash": fhash,
                        "chunk_id": f"{fhash}-{len(chunks)}",
                    },
                )
            )
    return ProcessedPDF(filename=filename, file_hash=fhash, num_pages=total, chunks=chunks)
