import os
import qdrant_client
from dotenv import load_dotenv

from llama_index.core import Settings, VectorStoreIndex, PropertyGraphIndex
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.query_engine import SubQuestionQueryEngine
from llama_index.core.question_gen import LLMQuestionGenerator

# Load Environment & Settings
load_dotenv()
Settings.llm = GoogleGenAI(
    model="gemini-3.5-flash-lite",
    api_key=os.environ.get("GOOGLE_API_KEY")
)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

print("Loading Persistent Databases...")

# Load Existing Qdrant (Vector)
qdrant_c = qdrant_client.QdrantClient(path="./qdrant_db")
vector_store = QdrantVectorStore(client=qdrant_c, collection_name="engineering_context")
vector_index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
vector_query_engine = vector_index.as_query_engine(similarity_top_k=4)

# Connect to Local Neo4j (Graph)
graph_store = Neo4jPropertyGraphStore(
    username=os.environ.get("NEO4J_USERNAME"),
    password=os.environ.get("NEO4J_PASSWORD"),
    url=os.environ.get("NEO4J_URI"),
)
graph_index = PropertyGraphIndex.from_existing(property_graph_store=graph_store)
graph_query_engine = graph_index.as_query_engine(include_text=True)

# Wrap Engines as Tools
vector_tool = QueryEngineTool(
    query_engine=vector_query_engine,
    metadata=ToolMetadata(
        name="vector_search",
        description=(
            "Best for semantic content: how features work, bug root causes, "
            "implementation details, code snippets, and Confluence/Slack discussions."
        ),
    ),
)

graph_tool = QueryEngineTool(
    query_engine=graph_query_engine,
    metadata=ToolMetadata(
        name="graph_search",
        description=(
            "Best for entity relationships and multi-hop lookups: who owns a ticket, "
            "which PRs resolve which Jira issues, team assignments, and dependencies."
        ),
    ),
)

# Initialize the Hybrid Sub-Question Engine
# 5. Initialize the Hybrid Sub-Question Engine
question_gen = LLMQuestionGenerator.from_defaults(llm=Settings.llm)

hybrid_engine = SubQuestionQueryEngine.from_defaults(
    query_engine_tools=[vector_tool, graph_tool],
    question_gen=question_gen,
    use_async=False,  # Runs sequentially to respect Gemini Free-Tier 15 RPM limit
    verbose=True      # Prints the generated sub-questions and chosen tools
)

if __name__ == "__main__":
    print("\nHybrid Synthesis Engine Ready!")

    while True:
        user_query = input("\nAsk a hybrid question: ")
        if user_query.lower() in ["exit", "quit"]:
            break

        print("\nDecomposing & Synthesizing...")
        response = hybrid_engine.query(user_query)
        print(f"\n--- HYBRID ANSWER ---\n{response.response}\n---------------------")