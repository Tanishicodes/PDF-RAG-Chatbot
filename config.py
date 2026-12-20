"""Central configuration. Values can be overridden through environment variables / .env."""
import os

from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", GROQ_MODELS[0])

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))
# Minimum cosine similarity (0-1) for a chunk to be used. Below this the bot says "not found"
# instead of asking the LLM, which is the first line of defence against hallucination.
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.20"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "50"))


def get_env_api_key() -> str:
    """Return the Groq API key from the environment / .env file (empty string if missing)."""
    return os.getenv("GROQ_API_KEY", "").strip()
