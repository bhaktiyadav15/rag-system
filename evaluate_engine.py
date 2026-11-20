import os
import csv
import time
import qdrant_client
from dotenv import load_dotenv

from llama_index.core import Settings, VectorStoreIndex, PropertyGraphIndex
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.query_engine import RouterQueryEngine, SubQuestionQueryEngine
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.question_gen import LLMQuestionGenerator
from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator

# 1. Load Environment & Settings
load_dotenv()
Settings.llm = GoogleGenAI(
    model="gemini-3.5-flash-lite",
    api_key=os.environ.get("GOOGLE_API_KEY"),
)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Load Persistent Databases
print("Connecting to Qdrant and Neo4j...")
qdrant_c = qdrant_client.QdrantClient(path="./qdrant_db")
vector_store = QdrantVectorStore(client=qdrant_c, collection_name="engineering_context")
vector_index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
vector_query_engine = vector_index.as_query_engine(similarity_top_k=4)

graph_store = Neo4jPropertyGraphStore(
    username=os.environ.get("NEO4J_USERNAME"),
    password=os.environ.get("NEO4J_PASSWORD"),
    url=os.environ.get("NEO4J_URI"),
)
graph_index = PropertyGraphIndex.from_existing(property_graph_store=graph_store)
graph_query_engine = graph_index.as_query_engine(include_text=True)

# Shared Tools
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

# Initialize Both Engines
phase4_router = RouterQueryEngine(
    selector=LLMSingleSelector.from_defaults(),
    query_engine_tools=[vector_tool, graph_tool],
    verbose=False,
)

phase5_hybrid = SubQuestionQueryEngine.from_defaults(
    query_engine_tools=[vector_tool, graph_tool],
    question_gen=LLMQuestionGenerator.from_defaults(llm=Settings.llm),
    use_async=False,
    verbose=False,
)

# Initialize LLM-as-a-Judge Evaluators
faithfulness_eval = FaithfulnessEvaluator(llm=Settings.llm)
relevancy_eval = RelevancyEvaluator(llm=Settings.llm)

# Rate-Limit Safe Helper
def run_with_retry(fn, *args, **kwargs):
    """Retries on Gemini 429 rate-limit errors."""
    for attempt in range(3):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                print("Rate limit hit. Sleeping 60s...")
                time.sleep(60)
            else:
                raise e
    raise RuntimeError("Exceeded max retries due to rate limits.")

# Benchmark Test Set
TEST_QUESTIONS = [
    ("semantic","Which Pull Requests mention adding UI components for Tic-Tac-Toe, and what do their commit messages say?"),
    ("semantic","What is the commit message and list of changed files for PR-4021?"),
    ("relational","Which Pull Requests and Jira tickets were authored by Destiny Ford?"),
    ("relational","Which developers modified src/board.py, and what are their corresponding PR and ticket IDs?"),
    ("relational","Who modified tests/test_tic_tac_toe.py, and which tickets are those PRs linked to?"),
    ("hybrid","Which PRs modified src/game.py without modifying src/board.py, who authored them, and what features do their linked Jira tickets describe?"),
    ("hybrid","Compare the files changed and ticket details of all PRs authored by Destiny Ford against the PR authored by Benjamin Ramirez."),
    ("hybrid","Which developers worked on UI files for Tic-Tac-Toe, which exact UI files did they change, and what requirements are listed in their linked tickets?"),
    ("hybrid","Who authored the PR that introduced tests/test_tic114.py, what ticket does it resolve, and how does its scope compare to Chad Hale's PR-458?"),
    ("hybrid","Which PRs did not touch src/game.py at all, who authored them, and what do their linked tickets (TIC-131 and TIC-106) cover?"),
]
OUTPUT_CSV = "benchmark_results.csv"

def evaluate_engine(engine_name, engine, question):
    start = time.time()
    response = run_with_retry(engine.query, question)
    latency = round(time.time() - start, 2)

    time.sleep(10)  # Cooldown before judge calls
    faith_res = run_with_retry(faithfulness_eval.evaluate_response, response=response)

    time.sleep(10)
    rel_res = run_with_retry(relevancy_eval.evaluate_response, query=question, response=response)

    return {
        "engine": engine_name,
        "latency_sec": latency,
        "faithful": int(bool(faith_res.passing)),
        "relevant": int(bool(rel_res.passing)),
        "answer": str(response.response).replace("\n", " ").strip(),
    }

if __name__ == "__main__":
    fieldnames = ["category", "question", "engine", "latency_sec", "faithful", "relevant", "answer"]

    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, (category, question) in enumerate(TEST_QUESTIONS, start=1):
            print(f"\n[{i}/{len(TEST_QUESTIONS)}] ({category.upper()}) {question}")

            for name, engine in [("Phase4_Router", phase4_router), ("Phase5_Hybrid", phase5_hybrid)]:
                print(f"  Running {name}...")
                metrics = evaluate_engine(name, engine, question)
                row = {"category": category, "question": question, **metrics}
                writer.writerow(row)
                f.flush()  # Save immediately
                print(
                    f"  -> Latency: {metrics['latency_sec']}s | "
                    f"Faithful: {metrics['faithful']} | Relevant: {metrics['relevant']}"
                )
                time.sleep(15)  # Cooldown between engines

    print(f"\nBenchmark complete! Results saved to {OUTPUT_CSV}")