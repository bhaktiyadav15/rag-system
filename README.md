# Unified Engineering Context Engine: RAG-system

<img width="2878" height="1710" alt="image" src="https://github.com/user-attachments/assets/8b50cfbd-6e7b-496b-8939-3c440c52db66" />

## Problem Statment
Software engineers and product managers spend lot of their time searching for context across siloed platforms (Jira, Confluence, GitHub, Slack). When a new developer joins, onboarding is painfully slow because institutional knowledge is scattered and unstructured.

## The Solution
A multi-source RAG system that ingests cross-platform data, respects enterprise access controls, and answers complex technical questions with direct links to the source code, PRs, and Slack discussions.

## Architecture Overview

The system progresses from single-store retrieval to multi-database hybrid synthesis:

1. **Vector Search (`vector_search.py`):** Semantic retrieval over engineering text using persistent local Qdrant storage (`./qdrant_db`).
2. **Graph Search (`graph_search.py`):** Multi-hop relational retrieval over entities (developers, tickets, PRs, modified files) using Neo4j's Property Graph Store.
3. **Single Router (`unified_engine.py`):** Uses `RouterQueryEngine` with `LLMSingleSelector` to dynamically route each prompt to *either* Qdrant or Neo4j.
4. **Hybrid Synthesis (`hybrid_engine.py`):** Uses `SubQuestionQueryEngine` with `LLMQuestionGenerator` to decompose complex queries into sub-questions, query *both* Qdrant and Neo4j sequentially, and synthesize a unified answer.

## Setup

### 1. Prerequisites 
1. Python 3.12+
2. Neo4j Desktop running a local database instance (bolt://localhost:7687)
3. API keys for Google Gemini (and OpenAI if regenerating synthetic data with fic_data.py)

### 2. Environment Variables
Create a `.env` file in the project root directory:

```env
GOOGLE_API_KEY=your_google_ai_studio_api_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_local_neo4j_password
```

## Usage

Ensure your local **Neo4j Desktop** database is running before executing any script.

### 1. Build the Knowledge Graph
Populate Neo4j with extracted entities and relationships from the synthetic dataset:
```bash
cd rag-system
python3 graph_search.py
```

### 2. Run the CLI Engines
Running `unified_engine.py` for the first time will automatically embed the synthetic dataset into `./qdrant_db` for persistent reuse.

```bash
# Single Router (Single Database Selection)
python3 unified_engine.py

# Hybrid Synthesis Engine (Sub-Question Decomposition)
python3 hybrid_engine.py
```

### 3. Launch the Interactive Streamlit Frontend
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. Use the sidebar to toggle live between **Single Router** and **Hybrid Sub-Question** and inspect routing decisions, latency, and retrieved source nodes under each answer.



