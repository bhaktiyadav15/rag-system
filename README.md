# Unified Engineering Context Engine (Hybrid Vector + Graph RAG)

[![CI](https://github.com/bhaktiyadav15/rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/bhaktiyadav15/rag-system/actions/workflows/ci.yml)

A full-stack hybrid Retrieval-Augmented Generation (RAG) application unifying **semantic vector search (Qdrant)** and **knowledge graph traversal (Neo4j)** to answer complex software engineering queries across Jira tickets, GitHub Pull Requests, Confluence design docs, and Slack threads.

Developed as an M.Sc. Data Science project at **TU Dortmund**, this system benchmarks **Single-Store Routing** (`RouterQueryEngine`) against **Hybrid Sub-Question Synthesis** (`SubQuestionQueryEngine`) on latency, faithfulness, and relevancy, complete with an interactive **Streamlit Trace Inspector** and **Docker Compose** deployment.

---

## System Architecture

```text
                        ┌──────────────────────────────────┐
                        │      Streamlit UI (app.py)       │
                        │  Chat + Routing Trace Inspector  │
                        └────────────────┬─────────────────┘
                                         │
                        ┌────────────────▼─────────────────┐
                        │     Orchestration (engines.py)   │
                        │  • Single Router (LLMSingleSel.) │
                        │  • Hybrid Sub-Question Engine    │
                        └────────┬────────────────┬────────┘
                                 │                │
               ┌─────────────────▼──┐          ┌──▼─────────────────┐
               │   vector_search    │          │    graph_search    │
               │ (similarity_top_k=4│          │ (include_text=True)│
               └─────────┬──────────┘          └──────────┬─────────┘
                         │                                │
               ┌─────────▼──────────┐          ┌──────────▼─────────┐
               │   Qdrant (Local)   │          │   Neo4j 5 + APOC   │
               │  BGE-small-en-v1.5 │          │ PropertyGraphIndex │
               └────────────────────┘          └────────────────────┘
```

### Core Stack
* **Orchestration:** LlamaIndex (`0.14.26`)
* **LLM & Judge:** Google Gemini (`gemini-3.5-flash-lite`) via `GoogleGenAI` and Pydantic structured outputs
* **Local Embeddings:** `BAAI/bge-small-en-v1.5` (`HuggingFaceEmbedding` running on CPU)
* **Vector Database:** Qdrant (persistent local index at `./qdrant_db`, `similarity_top_k=4`)
* **Graph Database:** Neo4j 5 Community with APOC (`PropertyGraphIndex` over Bolt)
* **Frontend & DevOps:** Streamlit, Docker & Docker Compose, Pytest, Ruff, GitHub Actions

---

## Retrieval Strategies

1. **Single Router (`Single_Router`):** Uses `RouterQueryEngine` + `LLMSingleSelector` to classify user intent and route the full query to *either* Qdrant (`vector_search`) or Neo4j (`graph_search`). Best for low-latency queries and preserving full prompt context.
2. **Hybrid Synthesis (`Hybrid_Engine`):** Uses `SubQuestionQueryEngine` + `LLMQuestionGenerator` to decompose multi-part questions into sequential sub-questions (`use_async=False`), query both stores, and synthesize a unified response.

---

## Benchmark Results & Key Findings

Evaluated across **153 synthetic engineering artifacts** on a 10-query benchmark suite (5 hybrid, 3 relational, 2 semantic) using LlamaIndex's `FaithfulnessEvaluator` and `RelevancyEvaluator` (`gemini-3.5-flash-lite`):

| Category | Engine | Queries | Avg. Latency (s) | Faithfulness | Relevancy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **hybrid** | `Hybrid_Engine` | 5 | 19.37 | 0.80 | 0.80 |
| **hybrid** | `Single_Router` | 5 | 8.40 | 0.80 | 0.60 |
| **relational** | `Hybrid_Engine` | 3 | 13.63 | 0.67 | 1.00 |
| **relational** | `Single_Router` | 3 | 7.17 | 0.67 | 1.00 |
| **semantic** | `Hybrid_Engine` | 2 | 8.76 | 1.00 | 0.50 |
| **semantic** | `Single_Router` | 2 | 6.10 | 1.00 | 0.50 |

### Key Takeaways
* **~2× Faster Routing:** `Single_Router` cut average response latency roughly in half across every category (`6.10s–8.40s` vs. `8.76s–19.37s`) by avoiding multi-step sub-question decomposition (`use_async=False` under Gemini's 15 RPM limit).
* **Hybrid Advantage on Multi-Hop Queries:** On complex cross-store queries combining relational lookups and unstructured explanations (`hybrid`), `Hybrid_Engine` improved relevancy (`0.80` vs. `0.60`) while maintaining equal faithfulness (`0.80`).
* **Over-Decomposition & Negation Trade-offs:** On a compact corpus, decomposing queries into isolated sub-questions can strip shared context or struggle with negative constraints (e.g., *"PRs that did NOT touch `src/game.py`"*), where intact single-store routing preserves relational structure better.

---

## Project Structure

```text
rag-system/
├── .github/workflows/ci.yml      # GitHub Actions CI (Ruff linting + Pytest)
├── src/
│   ├── config.py                 # Env loading, paths, and LlamaIndex global Settings
│   ├── stores.py                 # Persistent Qdrant vector store & Neo4j graph connectors
│   ├── engines.py                # QueryEngineTools, RouterQueryEngine & SubQuestionQueryEngine
│   ├── ingestion/
│   │   ├── generate_data.py      # Pydantic-validated synthetic artifact generator (Gemini)
│   │   ├── ingest_vector.py      # Local Qdrant embedding & indexing pipeline
│   │   └── ingest_graph.py       # Throttled Neo4j triplet extraction (SimpleLLMPathExtractor)
│   └── evaluation/
│       ├── benchmark.py          # Faithfulness & relevancy evaluation with 429 retry logic
│       └── summarise.py          # Benchmark CSV aggregation & summary metrics
├── tests/
│   └── test_engine.py            # Offline unit tests (MockLLM, retry backoff, CSV schema)
├── app.py                        # Streamlit UI with session caching & Trace Inspector
├── Dockerfile                    # Python 3.12 image with CPU PyTorch & pre-cached BGE model
├── docker-compose.yml            # Multi-container stack (Streamlit app + Neo4j 5 with APOC)
├── .dockerignore                 # Docker build context exclusions
└── requirements.txt              # Python dependencies
```

---

## Quickstart

### 1. Clone & Configure Environment
```bash
git clone [https://github.com/bhaktiyadav15/rag-system.git](https://github.com/bhaktiyadav15/rag-system.git)
cd rag-system
```

Create a `.env` file in the repository root:
```env
GOOGLE_API_KEY=your_gemini_api_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
```

---

### Option A: Run with Docker Compose (Recommended)

Docker Compose starts **Neo4j 5 (with APOC)** and the **Streamlit RAG app** together with health checks and persistent volumes for `./qdrant_db` and `neo4j_data`:

```bash
# 1. Build and start Neo4j + Streamlit containers
docker compose up -d --build

# 2. Ingest data into Qdrant and Neo4j (first-time setup)
docker compose exec rag-app python -m src.ingestion.ingest_vector
docker compose exec rag-app python -m src.ingestion.ingest_graph
```

* **Streamlit UI:** `http://localhost:8501`
* **Neo4j Browser:** `http://localhost:7474`

---

### Option B: Run Locally with Python 3.12+

Ensure Neo4j is running locally at `bolt://localhost:7687`, then install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### 1. Data Generation & Ingestion
```bash
# Optional: generate cross-linked synthetic engineering artifacts
python3 -m src.ingestion.generate_data

# Build persistent local Qdrant vector index (./qdrant_db)
python3 -m src.ingestion.ingest_vector

# Extract entities & relationships into Neo4j
python3 -m src.ingestion.ingest_graph
```

#### 2. Launch the Interactive UI
```bash
streamlit run app.py
```

#### 3. Run Benchmarks & Offline Tests
```bash
# Run LLM-as-a-judge benchmark and generate summary
python3 -m src.evaluation.benchmark
python3 -m src.evaluation.summarise

# Run offline linting and unit tests
ruff check .
pytest -v
```

---

## Rate-Limit Engineering (Gemini 15 RPM Free Tier)

* **Local CPU Embeddings:** `BAAI/bge-small-en-v1.5` runs locally (and is pre-cached in the Docker image layer), reserving 100% of API quota for LLM reasoning and triplet extraction.
* **Sequential Sub-Questions:** `SubQuestionQueryEngine` sets `use_async=False` to avoid concurrent request bursts.
* **Resilient Benchmarking:** `benchmark.py` handles `429 RESOURCE_EXHAUSTED` responses with 60s exponential backoff and incremental CSV checkpointing.