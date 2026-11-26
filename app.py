import time
from typing import Any

import streamlit as st

from src.engines import load_engines

st.set_page_config(
    page_title="Unified Engineering Context Engine",
    layout="wide",
)


@st.cache_resource
def get_cached_engines() -> tuple[Any, Any]:
    """Load Qdrant, Neo4j, and both RAG engines once per Streamlit session."""
    return load_engines()


def extract_trace(response: Any) -> dict[str, Any]:
    """Extract routing decisions and retrieved source chunks from a LlamaIndex response."""
    trace: dict[str, Any] = {"routing": None, "sources": []}

    metadata = getattr(response, "metadata", None) or {}
    if "selector_result" in metadata:
        selector_result = metadata["selector_result"]
        selections = getattr(selector_result, "selections", [])
        if selections:
            trace["routing"] = [
                {"index": sel.index, "reason": sel.reason}
                for sel in selections
            ]

    for node in getattr(response, "source_nodes", []) or []:
        text = node.get_content() if hasattr(node, "get_content") else str(node)
        trace["sources"].append(
            {
                "score": round(node.score, 3) if getattr(node, "score", None) is not None else "N/A",
                "snippet": text[:400] + ("..." if len(text) > 400 else ""),
            }
        )

    return trace


# --- Sidebar ---
with st.sidebar:
    st.title("Engine Controls")
    engine_mode = st.radio(
        "Select Retrieval Strategy",
        options=["Single Router (Fast)", "Hybrid Synthesis (Sub-Question)"],
        index=0,
    )

    st.divider()
    st.subheader("System Status")
    try:
        router_engine, hybrid_engine = get_cached_engines()
        st.success("Qdrant (Local) & Neo4j (Bolt) Connected")
    except Exception as e:  # noqa: BLE001
        st.error(f"Database Connection Error:\n{e}")
        st.stop()

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Chat Interface ---
st.title("Unified Engineering Context Engine")
st.caption("Hybrid Vector (Qdrant) + Knowledge Graph (Neo4j) RAG")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "trace" in msg:
            with st.expander(f"🔍 Trace Inspector ({msg['engine']} | {msg['latency']}s)"):
                if msg["trace"]["routing"]:
                    st.markdown("**Routing Decision:**")
                    for sel in msg["trace"]["routing"]:
                        st.markdown(f"- Tool `{sel['index']}`: {sel['reason']}")
                st.markdown("**Retrieved Context Chunks:**")
                for idx, src in enumerate(msg["trace"]["sources"], start=1):
                    st.markdown(f"**Chunk {idx}** (Score: `{src['score']}`)")
                    st.code(src["snippet"], language="text")

if prompt := st.chat_input("Ask about Jira tickets, GitHub PRs, docs, or Slack threads..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    active_engine = hybrid_engine if "Hybrid" in engine_mode else router_engine

    with (
        st.chat_message("assistant"),
        st.spinner(f"Running {engine_mode}..."),
    ):
        start_time = time.time()
        try:
            response = active_engine.query(prompt)
            latency = round(time.time() - start_time, 2)
            answer = str(response)
            trace = extract_trace(response)

            st.markdown(answer)
            with st.expander(f"Trace Inspector ({engine_mode} | {latency}s)"):
                if trace["routing"]:
                    st.markdown("**Routing Decision:**")
                    for sel in trace["routing"]:
                        st.markdown(f"- Tool `{sel['index']}`: {sel['reason']}")
                st.markdown("**Retrieved Context Chunks:**")
                for idx, src in enumerate(trace["sources"], start=1):
                    st.markdown(f"**Chunk {idx}** (Score: `{src['score']}`)")
                    st.code(src["snippet"], language="text")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "engine": engine_mode,
                    "latency": latency,
                    "trace": trace,
                }
            )
        except Exception as e:  # noqa: BLE001
            st.error(f"Query Error:\n{e}")