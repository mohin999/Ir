# LTU Hybrid RAG Chatbot v2.0

Intelligent FAQ chatbot for Lawrence Technological University using
**Hybrid BM25 + Semantic Search with Domain-Aware Query Expansion**.

Covers three domains:
- Admissions — applications, fees, requirements, deadlines
- Academic Calendar — semester dates, registration, exams
- Faculty — professors, departments, research, contact info

---

## Architecture

```
User Question
     │
     ▼
① Query Expansion (domain-aware synonym expansion)
     │
     ├─────────────────────┐
     ▼                     ▼
② BM25 Search         ③ Semantic Search
   (keyword match)       (vector cosine)
   top-20 chunks         top-20 chunks
     │                     │
     └──────────┬──────────┘
                ▼
         ④ RRF Fusion
            (Reciprocal Rank Fusion)
            weighted BM25 + Semantic
            top-5 best chunks
                │
                ▼
         ⑤ Confidence check
            score < 0.35 → fallback
                │
                ▼
         ⑥ LLM Generation
            Ollama / mistral
            domain-specific prompt
                │
                ▼
            Answer + sources
            + confidence score
```

---

## Quick Start

### Prerequisites
- Python 3.10+
- Node.js 18+
- Ollama installed and running

### Step 1 — Install Ollama + model
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull mistral
ollama serve &
```

### Step 2 — Backend setup
```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Step 3 — Add your documents

Place your LTU documents in `backend/data/`. Files are auto-tagged by name:

| Filename contains | Tagged as |
|---|---|
| admiss, apply, tuition, financial | admissions |
| calendar, schedule, semester, dates | calendar |
| faculty, professor, staff, directory | faculty |
| anything else | general |

Documents to add:
```
backend/data/
├── LTU_Admissions_Knowledge_Base.docx   ← from previous project
├── LTU_Academic_Calendar_2025_2026.txt  ← already included
├── LTU_Faculty_Directory.txt            ← already included
└── (add more .docx / .pdf / .txt files)
```

### Step 4 — Build vector database
```bash
cd backend
source venv/bin/activate
python ingest.py
```

### Step 5 — Start backend
```bash
python main.py
```
API runs at http://localhost:8000
Docs at http://localhost:8000/docs

### Step 6 — Start frontend
```bash
cd frontend
npm install
npm start
```
UI opens at http://localhost:3000

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/ask` | Ask a question |
| GET | `/health` | Status + chunk counts per domain |
| GET | `/stats` | Retrieval config and model info |
| GET | `/domains` | List available domains |
| GET | `/docs` | Swagger interactive docs |

### Example request
```json
POST /ask
{
  "question": "What TOEFL score do I need?",
  "domain": "admissions",
  "include_debug": true
}
```

### Example response
```json
{
  "answer": "International students at LTU need a minimum TOEFL score of 79 (internet-based)...",
  "domain": "admissions",
  "sources": ["LTU_Admissions_Knowledge_Base.docx"],
  "is_fallback": false,
  "confidence": 0.847,
  "response_time_ms": 1823,
  "expanded_query": "TOEFL score need english proficiency test language requirement ielts LTU..."
}
```

---

## Query Expansion Examples

| User types | Expanded to |
|---|---|
| "LTU fee" | "LTU fee cost price charge payment tuition application fee LTU Lawrence Technological..." |
| "fall start" | "fall start autumn fall semester august semester begin first day classes begin LTU..." |
| "who teaches CS" | "who teaches CS computer science computing software programming it information technology LTU..." |

---

## Configuration

Edit `backend/.env`:

```env
OLLAMA_MODEL=mistral
EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
RETRIEVAL_CANDIDATES=20
TOP_K_RESULTS=5
BM25_WEIGHT=0.4
SEMANTIC_WEIGHT=0.6
RRF_K=60
MIN_SIMILARITY_SCORE=0.35
```

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | Ollama + mistral (free, local) |
| Embeddings | BAAI/bge-large-en-v1.5 (free, local) |
| Keyword search | BM25Okapi (rank-bm25) |
| Vector search | ChromaDB (cosine similarity) |
| Fusion | Reciprocal Rank Fusion (RRF) |
| Query expansion | Rule-based domain-aware expansion |
| Backend | FastAPI + Uvicorn |
| Frontend | React 18 |

---

## Project Team
- Srii Akhillessh Gaddam
- Shaik Mohinpasha

Lawrence Technological University — Course Project
