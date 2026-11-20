import os
import time

import qdrant_client
import streamlit as st
from dotenv import load_dotenv
from llama_index.core import PropertyGraphIndex, Settings, VectorStoreIndex
from llama_index.core.query_engine import RouterQueryEngine, SubQuestionQueryEngine
from llama_index.core.question_gen import LLMQuestionGenerator
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore

# --- Page Config ---
st.set_page_config(
    page_title="Unified Engineering Context Engine",
    layout="wide",
)

# --- Cached Backend Initialization ---
@st.cache_resource(show_spinner="Connecting to Qdrant, Neo4j, and Gemini...")
def load_engines():
    load_dotenv()

    Settings.llm = GoogleGenAI(
        model="gemini-3.5-flash-lite",
        api_key=os.environ.get("GOOGLE_API_KEY"),
    )
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

    # Persistent Qdrant (Vector)
    qdrant_c = qdrant_client.QdrantClient(path="./qdrant_db")
    vector_store = QdrantVectorStore(client=qdrant_c, collection_name="engineering_context")
    vector_index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    vector_qe = vector_index.as_query_engine(similarity_top_k=4)

    # Local Neo4j (Graph)
    graph_store = Neo4jPropertyGraphStore(
        username=os.environ.get("NEO4J_USERNAME"),
        password=os.environ.get("NEO4J_PASSWORD"),
        url=os.environ.get("NEO4J_URI"),
    )
    graph_index = PropertyGraphIndex.from_existing(property_graph_store=graph_store)
    graph_qe = graph_index.as_query_engine(include_text=True)

    # Tools
    vector_tool = QueryEngineTool(
        query_engine=vector_qe,
        metadata=ToolMetadata(
            name="vector_search",
            description=(
                "Best for semantic content: how features work, bug root causes, "
                "implementation details, commit messages, and Confluence/Slack discussions."
            ),
        ),
    )

    graph_tool = QueryEngineTool(
        query_engine=graph_qe,
        metadata=ToolMetadata(
            name="graph_search",
            description=(
                "Best for entity relationships and multi-hop lookups: who owns a ticket, "
                "which PRs resolve which Jira issues, modified files, and dependencies."
            ),
        ),
    )

    # Single Router & Hybrid Engines
    router_engine = RouterQueryEngine(
        selector=LLMSingleSelector.from_defaults(),
        query_engine_tools=[vector_tool, graph_tool],
        verbose=False,
    )

    hybrid_engine = SubQuestionQueryEngine.from_defaults(
        query_engine_tools=[vector_tool, graph_tool],
        question_gen=LLMQuestionGenerator.from_defaults(llm=Settings.llm),
        use_async=False,  # Sequential execution for Gemini Free-Tier 15 RPM limit
        verbose=False,
    )

    return router_engine, hybrid_engine


def extract_trace(response, mode):
    """Pulls routing decisions or sub-question steps for display in the UI."""
    trace = {"mode": mode, "routing": None, "sources": []}

    # Single Router selector reasoning (if present)
    if response.metadata and "selector_result" in response.metadata:
        sel = response.metadata["selector_result"]
        if getattr(sel, "selections", None):
            choice = sel.selections[0]
            tool_name = "vector_search (Qdrant)" if choice.index == 0 else "graph_search (Neo4j)"
            trace["routing"] = f"**Selected:** `{tool_name}` — {choice.reason}"

    # Retrieved chunks or hybride engine sub-question Q&A pairs
    for node in getattr(response, "source_nodes", []):
        text = node.node.get_content().strip()
        score = getattr(node, "score", None)
        trace["sources"].append({"text": text[:600], "score": score})

    return trace


# --- Sidebar Controls ---
with st.sidebar:
    st.title("Engine Controls")

    engine_mode = st.radio(
        "Retrieval Architecture",
        options=["Hybrid: Hybrid Sub-Question", "Single: Single Router"],
        index=0,
        help="Single picks one database per query. Hybrid decomposes queries across both Qdrant and Neo4j.",
    )

    st.divider()
    st.markdown("**System Status**")
    try:
        router_engine, hybrid_engine = load_engines()
        st.success("Qdrant (Local) & Neo4j (Bolt) Connected")
    except Exception as e: # noqa: BLE001
        st.error(f"Database Connection Error:\n{e}")
        st.stop()

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Gemini Free Tier: wait ~15s between complex hybrid queries to stay under 15 RPM.")

# --- Main Chat Area ---
st.title("Unified Engineering Context Engine")
st.caption("Hybrid Vector (Qdrant) + Knowledge Graph (Neo4j) RAG powered by Gemini")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("trace"):
            with st.expander(f"🔍 Trace ({msg['trace']['mode']} • {msg['latency']}s)"):
                if msg["trace"]["routing"]:
                    st.markdown(msg["trace"]["routing"])
                for idx, src in enumerate(msg["trace"]["sources"], start=1):
                    score_txt = f" (score: {src['score']:.2f})" if src["score"] is not None else ""
                    st.markdown(f"**Source {idx}{score_txt}:**")
                    st.code(src["text"], language="text")

# Handle user input
if prompt := st.chat_input("Ask across Jira tickets, GitHub PRs, Confluence, and Slack..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    active_engine = hybrid_engine if "Hybrid" in engine_mode else router_engine

    with (
        st.chat_message("assistant"), 
        st.spinner(f"Running {engine_mode}...")
    ):
            start_time = time.time()
            try:
                response = active_engine.query(prompt)
                latency = round(time.time() - start_time, 2)
                answer = str(response.response)
                trace = extract_trace(response, engine_mode)

                st.markdown(answer)
                with st.expander(f"Trace ({engine_mode} • {latency}s)"):
                    if trace["routing"]:
                        st.markdown(trace["routing"])
                    for idx, src in enumerate(trace["sources"], start=1):
                        score_txt = f" (score: {src['score']:.2f})" if src["score"] is not None else ""
                        st.markdown(f"**Source {idx}{score_txt}:**")
                        st.code(src["text"], language="text")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "latency": latency,
                    "trace": trace,
                })
            except Exception as e: # noqa: BLE001
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    st.warning("Gemini Free-Tier rate limit (15 RPM) reached. Wait 30–60 seconds and try again.")
                else:
                    st.error(f"Query failed: {e}")