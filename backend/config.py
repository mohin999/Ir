"""
config.py — Central settings for LTU Hybrid RAG Chatbot
Covers: Admissions | Academic Calendar | Professor/Faculty data
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")


class Settings:
    # ── Ollama (free local LLM) ───────────────────────────────
    OLLAMA_URL: str   = os.getenv("OLLAMA_URL",   "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3")

    # ── Embeddings (local, no key needed) ─────────────────────
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")

    # ── ChromaDB ──────────────────────────────────────────────
    CHROMA_PERSIST_DIR: str     = os.getenv("CHROMA_PERSIST_DIR", "./vectorstore")
    CHROMA_COLLECTION_NAME: str = "ltu_hybrid_kb"

    # ── Hybrid Retrieval ──────────────────────────────────────
    # Stage 1: retrieve more candidates for BM25+semantic
    RETRIEVAL_CANDIDATES: int     = int(os.getenv("RETRIEVAL_CANDIDATES", "20"))
    # Stage 2: final top-K passed to LLM
    TOP_K_RESULTS: int            = int(os.getenv("TOP_K_RESULTS", "5"))
    MIN_SIMILARITY_SCORE: float   = float(os.getenv("MIN_SIMILARITY_SCORE", "0.35"))
    # RRF constant (standard = 60)
    RRF_K: int                    = int(os.getenv("RRF_K", "60"))
    # BM25 weight vs semantic weight in final fusion (must sum to 1.0)
    BM25_WEIGHT: float            = float(os.getenv("BM25_WEIGHT", "0.4"))
    SEMANTIC_WEIGHT: float        = float(os.getenv("SEMANTIC_WEIGHT", "0.6"))

    # ── Chunking ──────────────────────────────────────────────
    CHUNK_SIZE: int    = 400
    CHUNK_OVERLAP: int = 60

    # ── App ───────────────────────────────────────────────────
    APP_HOST: str  = os.getenv("APP_HOST",  "0.0.0.0")
    APP_PORT: int  = int(os.getenv("APP_PORT", "8000"))
    APP_ENV: str   = os.getenv("APP_ENV",   "development")
    FRONTEND_URL: str = os.getenv("FRONTEND_URL", "http://localhost:3000")

    # ── Data ──────────────────────────────────────────────────
    DATA_DIR: Path = Path(__file__).parent / "data"

    # ── Domain tags ───────────────────────────────────────────
    # Used for filtering and topic routing
    DOMAINS = ["admissions", "calendar", "faculty"]

    # ── Fallback ──────────────────────────────────────────────
    FALLBACK_MESSAGE: str = (
        "I don't have enough information to answer that confidently.\n\n"
        "Please contact LTU directly:\n"
        "Email : admissions@ltu.edu\n"
        "Phone : 248-204-3160\n"
        "Text  : 248-450-0116\n"
        "Hours : Mon-Fri, 8:00 a.m. - 4:30 p.m.\n"
        "Web   : https://www.ltu.edu"
    )


settings = Settings()
