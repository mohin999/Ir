"""
rag.py
------
Hybrid RAG pipeline for LTU chatbot.
Covers: Admissions | Academic Calendar | Faculty/Professor data

Pipeline:
  1. Query Expansion  — domain-aware synonym expansion
  2. BM25 Retrieval   — keyword/exact term matching (rank_bm25)
  3. Semantic Search  — vector cosine similarity (ChromaDB)
  4. RRF Fusion       — Reciprocal Rank Fusion merges both lists
  5. Confidence check — fallback if no good match
  6. LLM Generation   — Ollama generates grounded answer
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Dict

import requests
from loguru import logger
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import chromadb
from chromadb.config import Settings as ChromaSettings

from config import settings
from query_expansion import expand_query, ExpandedQuery


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    text: str
    source: str
    domain: str
    chunk_index: int
    bm25_score: float   = 0.0
    sem_score: float    = 0.0
    rrf_score: float    = 0.0


@dataclass
class RAGResponse:
    answer: str
    sources: List[str]
    domain: str
    chunks_used: List[RetrievedChunk]
    is_fallback: bool  = False
    confidence: float  = 0.0
    expanded_query: str = ""


# ── System prompts per domain ─────────────────────────────────────────────────

SYSTEM_PROMPTS = {
    "admissions": """You are the official Admissions Assistant for Lawrence Technological University (LTU).
Answer ONLY using the provided context from LTU's admissions knowledge base.
Be friendly, accurate, and concise. Use bullet points for lists of requirements or steps.
Always mention specific numbers, dates, and deadlines when available in the context.
If the context lacks enough detail, say so and direct the student to admissions@ltu.edu or 248-204-3160.""",

    "calendar": """You are the Academic Calendar Assistant for Lawrence Technological University (LTU).
Answer ONLY using the provided context from LTU's academic calendar.
Be precise about dates, deadlines, and semester schedules.
Format dates clearly. If a specific date is not in the context, say so honestly.
Direct users to ltu.edu/academics-calendar/ for the complete calendar.""",

    "faculty": """You are the Faculty Information Assistant for Lawrence Technological University (LTU).
Answer ONLY using the provided context from LTU's faculty directory.
Provide accurate information about professors, their departments, research areas, and contact info.
If specific faculty information is not in the context, direct users to ltu.edu/faculty.""",

    "general": """You are the official FAQ Assistant for Lawrence Technological University (LTU).
Answer ONLY using the provided context. Do not make up information.
Be friendly, concise, and helpful. Use bullet points for lists.
If the context does not contain enough information, direct users to admissions@ltu.edu or 248-204-3160.""",
}


# ── RAG Engine ────────────────────────────────────────────────────────────────

class HybridRAGEngine:
    """
    Hybrid retrieval engine combining BM25 + Semantic search
    with domain-aware query expansion and RRF fusion.
    """

    def __init__(self):
        logger.info("Initializing LTU Hybrid RAG Engine...")

        # Embedding model
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)

        # ChromaDB
        logger.info(f"Connecting to ChromaDB: {settings.CHROMA_PERSIST_DIR}")
        self.chroma_client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        count = self.collection.count()
        logger.info(f"ChromaDB: {count} chunks loaded")

        # Load all documents into memory for BM25
        self._bm25_index: Optional[BM25Okapi] = None
        self._all_docs: Optional[Dict]         = None
        self._build_bm25_index()

        logger.success(f"Hybrid RAG Engine ready | Ollama: {settings.OLLAMA_MODEL}")

    # ── BM25 index ────────────────────────────────────────────

    def _build_bm25_index(self):
        """Build BM25 index over all stored chunks."""
        if self.collection.count() == 0:
            logger.warning("No chunks in ChromaDB. Run python ingest.py first.")
            return

        logger.info("Building BM25 index over all chunks...")
        self._all_docs = self.collection.get(include=["documents", "metadatas"])
        tokenized = [
            re.findall(r'\b\w+\b', doc.lower())
            for doc in self._all_docs["documents"]
        ]
        self._bm25_index = BM25Okapi(tokenized)
        logger.info(f"BM25 index built: {len(self._all_docs['documents'])} documents")

    def rebuild_bm25(self):
        """Call this after re-ingesting documents."""
        self._build_bm25_index()

    # ── Step 1: Query Expansion ───────────────────────────────

    def _expand(self, question: str) -> ExpandedQuery:
        result = expand_query(question)
        logger.debug(f"Domain: {result.domain} | Added: {result.added_terms[:5]}")
        return result

    # ── Step 2: BM25 Retrieval ────────────────────────────────

    def _bm25_retrieve(self, expanded_query: str, n: int) -> List[Dict]:
        if self._bm25_index is None or self._all_docs is None:
            return []

        tokens = re.findall(r'\b\w+\b', expanded_query.lower())
        scores = self._bm25_index.get_scores(tokens)

        # Get top-n indices sorted by score
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:n]

        results = []
        for rank, (idx, score) in enumerate(ranked):
            if score <= 0:
                continue
            meta = self._all_docs["metadatas"][idx]
            results.append({
                "rank": rank,
                "text": self._all_docs["documents"][idx],
                "source": meta.get("source", "unknown"),
                "domain": meta.get("domain", "general"),
                "chunk_index": meta.get("chunk_index", 0),
                "bm25_score": round(float(score), 4),
                "chunk_id": f"{meta.get('source')}_{meta.get('chunk_index')}",
            })
        return results

    # ── Step 3: Semantic Retrieval ────────────────────────────

    def _semantic_retrieve(self, expanded_query: str, n: int) -> List[Dict]:
        embedding = self.embedding_model.encode([expanded_query]).tolist()
        results = self.collection.query(
            query_embeddings=embedding,
            n_results=min(n, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for rank, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            similarity = round(1.0 - (dist / 2.0), 4)
            chunks.append({
                "rank": rank,
                "text": doc,
                "source": meta.get("source", "unknown"),
                "domain": meta.get("domain", "general"),
                "chunk_index": meta.get("chunk_index", 0),
                "sem_score": similarity,
                "chunk_id": f"{meta.get('source')}_{meta.get('chunk_index')}",
            })
        return chunks

    # ── Step 4: RRF Fusion ────────────────────────────────────

    def _rrf_fusion(
        self,
        bm25_results: List[Dict],
        sem_results: List[Dict],
        top_k: int,
    ) -> List[RetrievedChunk]:
        """
        Reciprocal Rank Fusion:
        score(d) = w_bm25 * 1/(k + rank_bm25) + w_sem * 1/(k + rank_sem)
        """
        k = settings.RRF_K
        w_bm = settings.BM25_WEIGHT
        w_sem = settings.SEMANTIC_WEIGHT

        # Index by chunk_id
        bm25_map = {r["chunk_id"]: r for r in bm25_results}
        sem_map  = {r["chunk_id"]: r for r in sem_results}
        all_ids  = set(bm25_map) | set(sem_map)

        rrf_scores: Dict[str, float] = {}
        for cid in all_ids:
            bm_rank  = bm25_map[cid]["rank"] if cid in bm25_map else len(bm25_results) + 100
            sem_rank = sem_map[cid]["rank"]   if cid in sem_map  else len(sem_results)  + 100
            rrf_scores[cid] = w_bm * (1.0 / (k + bm_rank)) + w_sem * (1.0 / (k + sem_rank))

        top_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

        fused = []
        for cid in top_ids:
            data = sem_map.get(cid) or bm25_map.get(cid)
            fused.append(RetrievedChunk(
                text=data["text"],
                source=data["source"],
                domain=data.get("domain", "general"),
                chunk_index=data["chunk_index"],
                bm25_score=bm25_map[cid]["bm25_score"] if cid in bm25_map else 0.0,
                sem_score=sem_map[cid]["sem_score"]     if cid in sem_map  else 0.0,
                rrf_score=round(rrf_scores[cid], 6),
            ))
        return fused

    # ── Step 5: Confidence check ──────────────────────────────

    def _is_confident(self, chunks: List[RetrievedChunk]) -> tuple[bool, float]:
        if not chunks:
            return False, 0.0
        # Use top semantic score as confidence proxy
        best_sem = max((c.sem_score for c in chunks), default=0.0)
        avg_rrf  = round(sum(c.rrf_score for c in chunks) / len(chunks), 6)
        return best_sem >= settings.MIN_SIMILARITY_SCORE, round(best_sem, 4)

    # ── Step 6: LLM Generation ───────────────────────────────

    def _build_context(self, chunks: List[RetrievedChunk]) -> str:
        parts = []
        for i, c in enumerate(chunks, 1):
            parts.append(f"[Source {i} | {c.domain.upper()} | {c.source}]\n{c.text}")
        return "\n\n".join(parts)

    def _generate(self, question: str, context: str, domain: str) -> str:
        system = SYSTEM_PROMPTS.get(domain, SYSTEM_PROMPTS["general"])
        prompt = (
            f"{system}\n\n"
            f"Context from LTU knowledge base:\n"
            f"{'─' * 60}\n"
            f"{context}\n"
            f"{'─' * 60}\n\n"
            f"Question: {question}\n"
            f"Answer:"
        )
        try:
            resp = requests.post(
                f"{settings.OLLAMA_URL}/api/generate",
                json={
                    "model": settings.OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.15, "num_predict": 600},
                },
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
        except requests.exceptions.ConnectionError:
            logger.error("Ollama not running. Start with: ollama serve")
            return "The AI model is not running. Please start Ollama with: ollama serve"
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return settings.FALLBACK_MESSAGE

    # ── Public: full pipeline ─────────────────────────────────

    def answer(self, question: str, domain_filter: Optional[str] = None) -> RAGResponse:
        question = question.strip()
        logger.info(f"Question: {question!r}")

        # Step 1: Query expansion
        expanded = self._expand(question)
        domain = domain_filter or expanded.domain
        logger.info(f"Expanded query (domain={domain}): {expanded.expanded[:80]}...")

        n = settings.RETRIEVAL_CANDIDATES

        # Step 2: BM25 retrieval
        bm25_results = self._bm25_retrieve(expanded.expanded, n=n)
        logger.debug(f"BM25: {len(bm25_results)} candidates")

        # Step 3: Semantic retrieval
        sem_results = self._semantic_retrieve(expanded.expanded, n=n)
        logger.debug(f"Semantic: {len(sem_results)} candidates")

        # Step 4: RRF fusion
        fused_chunks = self._rrf_fusion(bm25_results, sem_results, top_k=settings.TOP_K_RESULTS)
        logger.debug(f"After RRF fusion: {len(fused_chunks)} chunks | top RRF={fused_chunks[0].rrf_score if fused_chunks else 'N/A'}")

        # Step 5: Confidence check
        confident, confidence = self._is_confident(fused_chunks)
        if not confident:
            logger.warning(f"Low confidence ({confidence}). Returning fallback.")
            return RAGResponse(
                answer=settings.FALLBACK_MESSAGE,
                sources=[],
                domain=domain,
                chunks_used=fused_chunks,
                is_fallback=True,
                confidence=confidence,
                expanded_query=expanded.expanded,
            )

        # Step 6: Generate answer
        context = self._build_context(fused_chunks)
        answer_text = self._generate(question, context, domain)
        sources = list(dict.fromkeys(c.source for c in fused_chunks))

        logger.success(f"Answer ready | domain={domain} | confidence={confidence} | sources={sources}")

        return RAGResponse(
            answer=answer_text,
            sources=sources,
            domain=domain,
            chunks_used=fused_chunks,
            is_fallback=False,
            confidence=confidence,
            expanded_query=expanded.expanded,
        )


# ── Singleton ─────────────────────────────────────────────────────────────────

_engine: Optional[HybridRAGEngine] = None

def get_engine() -> HybridRAGEngine:
    global _engine
    if _engine is None:
        _engine = HybridRAGEngine()
    return _engine
