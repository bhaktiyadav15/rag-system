import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.evaluation.benchmark import run_with_retry


def test_core_llamaindex_imports():
    """Verify LlamaIndex core and store/LLM/embedding plugins import cleanly."""
    from llama_index.core import PropertyGraphIndex, Settings, VectorStoreIndex
    from llama_index.core.query_engine import RouterQueryEngine, SubQuestionQueryEngine
    from llama_index.core.question_gen import LLMQuestionGenerator
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
    from llama_index.llms.google_genai import GoogleGenAI
    from llama_index.vector_stores.qdrant import QdrantVectorStore

    assert all([
        Settings,
        VectorStoreIndex,
        PropertyGraphIndex,
        RouterQueryEngine,
        SubQuestionQueryEngine,
        LLMQuestionGenerator,
        GoogleGenAI,
        HuggingFaceEmbedding,
        QdrantVectorStore,
        Neo4jPropertyGraphStore,
    ])


def test_query_engine_tool_metadata():
    """Ensure vector and graph QueryEngineTool objects initialize with valid metadata."""
    from llama_index.core.tools import QueryEngineTool, ToolMetadata

    mock_qe = MagicMock()
    vector_tool = QueryEngineTool(
        query_engine=mock_qe,
        metadata=ToolMetadata(
            name="vector_search",
            description="Semantic search over engineering docs.",
        ),
    )
    graph_tool = QueryEngineTool(
        query_engine=mock_qe,
        metadata=ToolMetadata(
            name="graph_search",
            description="Multi-hop relational lookup over Neo4j.",
        ),
    )

    assert vector_tool.metadata.name == "vector_search"
    assert graph_tool.metadata.name == "graph_search"


def test_subquestion_engine_initialization_with_mock_llm():
    """Verify SubQuestionQueryEngine wires up cleanly with LLMQuestionGenerator and use_async=False."""
    from llama_index.core.llms import MockLLM
    from llama_index.core.query_engine import SubQuestionQueryEngine
    from llama_index.core.question_gen import LLMQuestionGenerator
    from llama_index.core.tools import QueryEngineTool, ToolMetadata

    mock_llm = MockLLM()
    mock_tool = QueryEngineTool(
        query_engine=MagicMock(),
        metadata=ToolMetadata(name="vector_search", description="Mock tool"),
    )

    question_gen = LLMQuestionGenerator.from_defaults(llm=mock_llm)
    engine = SubQuestionQueryEngine.from_defaults(
        query_engine_tools=[mock_tool],
        question_gen=question_gen,
        llm=mock_llm,
        use_async=False,
    )

    assert engine is not None
    assert engine._use_async is False


def test_rate_limit_retry_helper():
    """Verify 429 rate-limit errors trigger backoff and succeed once recovered."""
    flaky_call = MagicMock(side_effect=[Exception("429 RESOURCE_EXHAUSTED"), "ok"])

    with patch("time.sleep", return_value=None) as mock_sleep:
        result = run_with_retry(flaky_call, max_retries=3)

    assert result == "ok"
    assert flaky_call.call_count == 2
    mock_sleep.assert_called_once_with(60)


def test_rate_limit_retry_reraises_non_quota_error():
    """Verify non-429 exceptions propagate immediately without sleeping."""
    failing_call = MagicMock(side_effect=ValueError("bad config"))

    with patch("time.sleep", return_value=None) as mock_sleep, pytest.raises(
        ValueError, match="bad config"
    ):
        run_with_retry(failing_call)

    mock_sleep.assert_not_called()


@pytest.mark.skipif(
    not os.path.exists("benchmark_results.csv"),
    reason="benchmark_results.csv is generated locally and not tracked in CI",
)
def test_benchmark_csv_schema():
    """Validate benchmark_results.csv columns and metric bounds when present."""
    df = pd.read_csv(Path("benchmark_results.csv"))
    expected_cols = {
        "category",
        "question",
        "engine",
        "latency_sec",
        "faithful",
        "relevant",
        "answer",
    }
    assert expected_cols.issubset(df.columns)
    assert df["faithful"].isin([0, 1]).all()
    assert df["relevant"].isin([0, 1]).all()
    assert (df["latency_sec"] >= 0).all()