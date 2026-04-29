"""
main.py — FastAPI backend for LTU Hybrid RAG Chatbot
Endpoints: /ask, /health, /stats, /domains
"""

from __future__ import annotations
import time
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from loguru import logger

from config import settings
from rag import get_engine, HybridRAGEngine


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("LTU Hybrid Chatbot API starting...")
    get_engine()
    logger.success("API ready")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="LTU Hybrid RAG Chatbot API",
    description="Hybrid BM25 + Semantic RAG with Query Expansion for LTU admissions, calendar, and faculty",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.FRONTEND_URL, "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ──────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    domain: Optional[str] = Field(None, description="Force domain: admissions | calendar | faculty")
    include_debug: bool = Field(False, description="Include expanded query and chunk scores")


class ChunkDebug(BaseModel):
    text: str
    source: str
    domain: str
    bm25_score: float
    sem_score: float
    rrf_score: float


class AskResponse(BaseModel):
    answer: str
    domain: str
    sources: List[str]
    is_fallback: bool
    confidence: float
    response_time_ms: int
    expanded_query: Optional[str] = None
    chunks: Optional[List[ChunkDebug]] = None


class HealthResponse(BaseModel):
    status: str
    total_chunks: int
    domains: dict
    ollama_model: str
    embedding_model: str


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest):
    engine: HybridRAGEngine = get_engine()
    start = time.time()

    try:
        result = engine.answer(body.question, domain_filter=body.domain)
    except Exception as e:
        logger.exception(f"Error: {e}")
        raise HTTPException(status_code=500, detail="Internal error. Please try again.")

    elapsed = int((time.time() - start) * 1000)

    chunks_debug = None
    if body.include_debug:
        chunks_debug = [
            ChunkDebug(
                text=c.text[:200],
                source=c.source,
                domain=c.domain,
                bm25_score=c.bm25_score,
                sem_score=c.sem_score,
                rrf_score=c.rrf_score,
            )
            for c in result.chunks_used
        ]

    return AskResponse(
        answer=result.answer,
        domain=result.domain,
        sources=result.sources,
        is_fallback=result.is_fallback,
        confidence=result.confidence,
        response_time_ms=elapsed,
        expanded_query=result.expanded_query if body.include_debug else None,
        chunks=chunks_debug,
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    engine: HybridRAGEngine = get_engine()

    # Count chunks per domain
    all_docs = engine.collection.get(include=["metadatas"])
    domain_counts = {"admissions": 0, "calendar": 0, "faculty": 0, "general": 0}
    for meta in all_docs.get("metadatas", []):
        d = meta.get("domain", "general")
        domain_counts[d] = domain_counts.get(d, 0) + 1

    return HealthResponse(
        status="ok",
        total_chunks=engine.collection.count(),
        domains=domain_counts,
        ollama_model=settings.OLLAMA_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
    )


@app.get("/stats")
async def stats():
    engine: HybridRAGEngine = get_engine()
    return {
        "collection": settings.CHROMA_COLLECTION_NAME,
        "total_chunks": engine.collection.count(),
        "retrieval_candidates": settings.RETRIEVAL_CANDIDATES,
        "top_k": settings.TOP_K_RESULTS,
        "rrf_k": settings.RRF_K,
        "bm25_weight": settings.BM25_WEIGHT,
        "semantic_weight": settings.SEMANTIC_WEIGHT,
        "min_similarity": settings.MIN_SIMILARITY_SCORE,
        "embedding_model": settings.EMBEDDING_MODEL,
        "llm_model": settings.OLLAMA_MODEL,
    }


@app.get("/domains")
async def domains():
    return {
        "domains": [
            {"id": "admissions", "label": "Admissions", "description": "Application process, requirements, fees, deadlines"},
            {"id": "calendar",   "label": "Academic Calendar", "description": "Semester dates, registration, exams, holidays"},
            {"id": "faculty",    "label": "Faculty & Professors", "description": "Faculty info, research, contact, office hours"},
        ]
    }


@app.exception_handler(Exception)
async def global_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Unexpected error."})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.APP_HOST, port=settings.APP_PORT,
                reload=settings.APP_ENV == "development")
