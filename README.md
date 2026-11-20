# Unified Engineering Context Engine: RAG-system

## Problem Statment
Software engineers and product managers spend up to 20% of their week searching for context across siloed platforms (Jira, Confluence, GitHub, Slack). When a new developer joins, onboarding is painfully slow because institutional knowledge is scattered and unstructured.

## The Solution
A multi-source RAG system that ingests cross-platform data, respects enterprise access controls, and answers complex technical questions with direct links to the source code, PRs, and Slack discussions.

## Prerequisites & Setup

### 1. Local Neo4j Setup
1. Install and open **Neo4j Desktop**.
2. Create and start a local database (default Bolt URI: `bolt://localhost:7687`).
3. Install the **APOC plugin** for your database (required by LlamaIndex for property graph schema mapping).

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
# Phase 4: AI Router (Single Database Selection)
python3 unified_engine.py

# Phase 5: Hybrid Synthesis Engine (Sub-Question Decomposition)
python3 hybrid_engine.py
```

### 3. Launch the Interactive Streamlit Frontend
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. Use the sidebar to toggle live between **Phase 4 (Single Router)** and **Phase 5 (Hybrid Sub-Question)** and inspect routing decisions, latency, and retrieved source nodes under each answer.
