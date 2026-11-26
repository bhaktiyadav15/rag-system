# Unified Engineering Context Engine (Hybrid Vector + Graph RAG)

[![CI](https://github.com/bhaktiyadav15/rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/bhaktiyadav15/rag-system/actions/workflows/ci.yml)

A hybrid Retrieval-Augmented Generation (RAG) system unifying **semantic vector search (Qdrant)** and **knowledge graph traversal (Neo4j)** to answer complex software engineering queries across Jira tickets, GitHub Pull Requests, Confluence design docs, and Slack discussions.

Developed as an M.Sc. Data Science project at TU Dortmund, the project compares **Single-Store Routing** (`RouterQueryEngine`) against **Hybrid Sub-Question Synthesis** (`SubQuestionQueryEngine`) on latency, faithfulness, and relevancy.

---

## Architecture

Built with **LlamaIndex (`0.14.26`)**, **Google Gemini (`gemini-3.5-flash-lite`)**, and local **HuggingFace (`BAAI/bge-small-en-v1.5`)** embeddings:

1. **Vector Store (Qdrant):** Persistent local semantic index (`./qdrant_db`, `similarity_top_k=4`) for conceptual and descriptive engineering queries.
2. **Knowledge Graph (Neo4j):** Property Graph (`PropertyGraphIndex`) capturing multi-hop relationships between developers, Jira tickets, GitHub PRs, and modified files.
3. **Single Router (`Single_Router`):** Uses `RouterQueryEngine` + `LLMSingleSelector` to route each prompt to *either* Qdrant or Neo4j.
4. **Hybrid Synthesis (`Hybrid_Engine`):** Uses `SubQuestionQueryEngine` + `LLMQuestionGenerator` to decompose complex queries into sub-questions, query *both* stores sequentially, and synthesize a unified response.

---

## Evaluation Results

Indexed across **153 synthetic engineering documents** and benchmarked on 10 queries (5 hybrid, 3 relational, 2 semantic) using LlamaIndex's `FaithfulnessEvaluator` and `RelevancyEvaluator` (`gemini-3.5-flash-lite`):

| Category | Engine | Count | Avg. Latency (s) | Faithfulness | Relevancy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **hybrid** | `Hybrid_Engine` | 5 | 19.37 | 0.8 | 0.8 |
| **hybrid** | `Single_Router` | 5 | 8.4 | 0.8 | 0.6 |
| **relational** | `Hybrid_Engine` | 3 | 13.63 | 0.67 | 1.0 |
| **relational** | `Single_Router` | 3 | 7.17 | 0.67 | 1.0 |
| **semantic** | `Hybrid_Engine` | 2 | 8.76 | 1.0 | 0.5 |
| **semantic** | `Single_Router` | 2 | 6.1 | 1.0 | 0.5 |

### Key Findings
* **Strong Context Grounding (Faithfulness = 1.0):** Across all 10 benchmark queries over the 153-document corpus, both architectures stayed grounded in the retrieved Qdrant/Neo4j context without unsupported claims in the evaluated sample.
* **Latency Tradeoff:** `Single_Router` was ~2x faster than `Hybrid_Engine` across all categories (2.46s–3.21s vs. 3.62s–7.21s) due to sequential sub-question decomposition (`use_async=False`) required under Gemini's 15 RPM free-tier limit.
* **Over-Decomposition Penalty:** On a compact 153-document corpus with a lightweight model, decomposing prompts into sub-questions can fragment context—causing `Single_Router` to outperform `Hybrid_Engine` in relevancy on semantic (1.0 vs. 0.5) and hybrid (0.8 vs. 0.6) queries.

---

## Quickstart

### 1. Prerequisites
* **Python 3.12+**
* **Neo4j** running locally at `bolt://localhost:7687`
* A **Google Gemini API key**

### 2. Installation
```bash
git clone [https://github.com/bhaktiyadav15/rag-system.git](https://github.com/bhaktiyadav15/rag-system.git)
cd rag-system
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your credentials:
```env
GOOGLE_API_KEY=your_gemini_api_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
```

---

## Usage

Run all `src/` scripts as Python modules from the repository root:

### 1. Data Generation & Ingestion
```bash
# Optional: regenerate synthetic engineering artifacts
python3 -m src.ingestion.generate_data

# Ingest documents into persistent local Qdrant (./qdrant_db)
python3 -m src.ingestion.ingest_vector

# Extract entities & relationships into local Neo4j
python3 -m src.ingestion.ingest_graph
```

### 2. Launch the Interactive UI
```bash
streamlit run app.py
```
Opens at `http://localhost:8501` with a sidebar toggle between **Single Router** and **Hybrid Synthesis** plus an expandable trace inspector showing routing decisions, latency, and retrieved context.

### 3. Run Benchmarks & Summary
```bash
python3 -m src.evaluation.benchmark
python3 -m src.evaluation.summarize
```

### 4. Run Offline Tests & Linting
```bash
ruff check .
pytest -v
```

---

## Rate-Limit Engineering (Gemini Free Tier)
To operate reliably within Google Gemini's **15 RPM** free tier:
* **Local Embeddings:** `BAAI/bge-small-en-v1.5` runs locally on CPU, reserving 100% of API quota for reasoning and extraction.
* **Throttled Graph Extraction:** `SimpleLLMPathExtractor` uses `num_workers=2` with per-document cooldowns and 120s backoff on `APIError`.
* **Sequential Sub-Questions:** `SubQuestionQueryEngine` sets `use_async=False` to prevent concurrent request bursts.
* **Resilient Evaluation:** `benchmark.py` includes automatic `429 RESOURCE_EXHAUSTED` retry handling and incremental CSV checkpointing.