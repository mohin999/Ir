"""
ingest.py
---------
Loads documents from backend/data/ for all three domains:
  - Admissions    (e.g. LTU_Admissions_Knowledge_Base.docx)
  - Calendar      (e.g. LTU_Academic_Calendar.docx / .txt)
  - Faculty       (e.g. LTU_Faculty_Directory.docx / .txt)

Each chunk is tagged with its domain so the retriever can filter.

Run once (or after updating documents):
    python ingest.py
"""

import os
import sys
import hashlib
from pathlib import Path
from typing import List, Dict

from loguru import logger
from docx import Document as DocxDocument
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings as ChromaSettings

from config import settings

logger.remove()
logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")

# ── Domain file naming convention ────────────────────────────────────────────
# Files containing these keywords in their name get tagged accordingly
DOMAIN_KEYWORDS = {
    "admissions":  ["admiss", "admission", "apply", "enroll", "tuition", "financial", "scholarship"],
    "calendar":    ["calendar", "schedule", "academic_cal", "semester", "dates"],
    "faculty":     ["faculty", "professor", "staff", "directory", "instructor"],
}


def detect_file_domain(filename: str) -> str:
    """Tag a file with its domain based on filename."""
    fn = filename.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        if any(kw in fn for kw in keywords):
            return domain
    return "general"


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_docx(path: Path) -> str:
    doc = DocxDocument(str(path))
    return "\n\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())


def load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text().strip() for page in reader.pages if page.extract_text()]
    return "\n\n".join(pages)


def load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_document(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".docx":  return load_docx(path)
    elif ext == ".pdf":  return load_pdf(path)
    elif ext in (".txt", ".md"): return load_txt(path)
    else:
        logger.warning(f"Unsupported type: {path.name}")
        return ""


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_document(text: str, source: str, domain: str) -> List[Dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [
        {
            "text": chunk,
            "metadata": {
                "source": source,
                "domain": domain,
                "chunk_index": i,
                "total_chunks": len(chunks),
            }
        }
        for i, chunk in enumerate(chunks)
        if len(chunk.strip()) > 50  # skip very short chunks
    ]


def make_id(source: str, index: int, text: str) -> str:
    return hashlib.md5(f"{source}_{index}_{text[:40]}".encode()).hexdigest()


# ── Vector store ──────────────────────────────────────────────────────────────

def build_vector_store(chunks: List[Dict], model: SentenceTransformer):
    client = chromadb.PersistentClient(
        path=settings.CHROMA_PERSIST_DIR,
        settings=ChromaSettings(anonymized_telemetry=False),
    )

    # Delete old collection and rebuild fresh
    try:
        client.delete_collection(settings.CHROMA_COLLECTION_NAME)
        logger.info("Cleared old collection")
    except Exception:
        pass

    collection = client.create_collection(
        name=settings.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    texts     = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    ids       = [make_id(c["metadata"]["source"], c["metadata"]["chunk_index"], c["text"]) for c in chunks]

    logger.info(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32).tolist()

    batch = 500
    for start in range(0, len(texts), batch):
        end = start + batch
        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )
        logger.info(f"  Stored {min(end, len(texts))}/{len(texts)} chunks")

    return collection


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    data_dir = settings.DATA_DIR
    if not data_dir.exists():
        logger.error(f"data/ folder not found at {data_dir}")
        logger.info("Create backend/data/ and add your .docx/.pdf/.txt files")
        sys.exit(1)

    supported = {".docx", ".pdf", ".txt", ".md"}
    files = [f for f in data_dir.iterdir() if f.suffix.lower() in supported]

    if not files:
        logger.error("No documents found in data/. Add your LTU knowledge base files.")
        sys.exit(1)

    logger.info(f"Found {len(files)} file(s)")

    all_chunks: List[Dict] = []
    domain_counts = {"admissions": 0, "calendar": 0, "faculty": 0, "general": 0}

    for fp in files:
        domain = detect_file_domain(fp.name)
        logger.info(f"  [{domain.upper()}] Loading: {fp.name}")
        text = load_document(fp)
        if not text.strip():
            logger.warning(f"  Empty document, skipping: {fp.name}")
            continue
        chunks = chunk_document(text, fp.name, domain)
        domain_counts[domain] += len(chunks)
        all_chunks.extend(chunks)
        logger.info(f"  → {len(chunks)} chunks")

    logger.info(f"\nTotal chunks: {len(all_chunks)}")
    for d, c in domain_counts.items():
        if c > 0:
            logger.info(f"  {d.capitalize():12}: {c} chunks")

    logger.info(f"\nLoading embedding model: {settings.EMBEDDING_MODEL}")
    model = SentenceTransformer(settings.EMBEDDING_MODEL)

    collection = build_vector_store(all_chunks, model)
    logger.success(f"\nIngestion complete! {collection.count()} chunks stored in ChromaDB.")
    logger.info(f"Vector store: {settings.CHROMA_PERSIST_DIR}")


if __name__ == "__main__":
    main()
