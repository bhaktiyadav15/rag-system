from llama_index.core.query_engine import RouterQueryEngine, SubQuestionQueryEngine
from llama_index.core.question_gen import LLMQuestionGenerator
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import QueryEngineTool, ToolMetadata

from src.config import configure_settings
from src.stores import get_graph_index, get_vector_index


def build_query_tools() -> list[QueryEngineTool]:
    """Create standardized Vector and Graph QueryEngineTools."""
    vector_index = get_vector_index()
    graph_index = get_graph_index()

    vector_tool = QueryEngineTool(
        query_engine=vector_index.as_query_engine(similarity_top_k=4),
        metadata=ToolMetadata(
            name="vector_search",
            description=(
                "Best for semantic, conceptual, and descriptive questions across "
                "Confluence docs, Slack discussions, and commit explanations."
            ),
        ),
    )

    graph_tool = QueryEngineTool(
        query_engine=graph_index.as_query_engine(include_text=True),
        metadata=ToolMetadata(
            name="graph_search",
            description=(
                "Best for relational, structural, and multi-hop queries linking "
                "developers, Jira tickets, GitHub PRs, and modified files."
            ),
        ),
    )

    return [vector_tool, graph_tool]


def load_engines() -> tuple[RouterQueryEngine, SubQuestionQueryEngine]:
    """Initialize both Single_Router and Hybrid_Engine with shared settings."""
    llm, _ = configure_settings()
    tools = build_query_tools()

    single_router_engine = RouterQueryEngine(
        selector=LLMSingleSelector.from_defaults(llm=llm),
        query_engine_tools=tools,
    )

    question_gen = LLMQuestionGenerator.from_defaults(llm=llm)
    hybrid_synthesis_engine = SubQuestionQueryEngine.from_defaults(
        query_engine_tools=tools,
        question_gen=question_gen,
        llm=llm,
        use_async=False,  # Sequential execution to respect Gemini 15 RPM limit
    )

    return single_router_engine, hybrid_synthesis_engine