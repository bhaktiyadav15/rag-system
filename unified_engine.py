import os
import qdrant_client
from dotenv import load_dotenv

from llama_index.core import Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.core import VectorStoreIndex, PropertyGraphIndex
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.query_engine import RouterQueryEngine
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core import SimpleDirectoryReader, StorageContext

# Load Environment & Settings
load_dotenv()
Settings.llm = GoogleGenAI(
    model="gemini-3.5-flash-lite", 
    api_key=os.environ.get("GOOGLE_API_KEY")
)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

print("Initializing Databases...")

# Connect to Qdrant (Vector)
# Note: Update this to point to a persistent local path if you saved your Phase 2 index to disk
qdrant_c = qdrant_client.QdrantClient(path="./qdrant_db")
collection_name = "engineering_context"
vector_store = QdrantVectorStore(client=qdrant_c, collection_name=collection_name)

if not qdrant_c.collection_exists(collection_name):
    print("Qdrant collection not found. Indexing synthetic data...")
    documents = SimpleDirectoryReader(
        input_dir="./fictional_data",
        recursive=True
    ).load_data()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    vector_index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True
    )
else:
    print("Loading existing Qdrant collection from disk...")
    vector_index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

vector_query_engine = vector_index.as_query_engine(similarity_top_k=3)

# Connect to Neo4j (Graph)
graph_store = Neo4jPropertyGraphStore(
    username=os.environ.get("NEO4J_USERNAME"),
    password=os.environ.get("NEO4J_PASSWORD"),
    url=os.environ.get("NEO4J_URI"),
)
graph_index = PropertyGraphIndex.from_existing(property_graph_store=graph_store)
graph_query_engine = graph_index.as_query_engine(include_text=True)

# Wrap Engines in Tools
print("Configuring AI Router...")
vector_tool = QueryEngineTool(
    query_engine=vector_query_engine,
    metadata=ToolMetadata(
        name="vector_search",
        description=(
            "Useful for answering semantic questions about the content of documents. "
            "Use this for questions about how a feature works, bug descriptions, "
            "code snippets, or specific text mentioned in Slack or Confluence."
        ),
    ),
)

graph_tool = QueryEngineTool(
    query_engine=graph_query_engine,
    metadata=ToolMetadata(
        name="graph_search",
        description=(
            "Useful for answering relational and multi-hop questions. "
            "Use this when asked about who worked on what, dependencies between tickets and PRs, "
            "or tracing the lifecycle of a feature across Jira, GitHub, and Slack."
        ),
    ),
)

# Initialize the Unified Router
query_engine = RouterQueryEngine(
    selector=LLMSingleSelector.from_defaults(),
    query_engine_tools=[vector_tool, graph_tool],
    verbose=True # This will print out WHICH database the AI chose to use
)

if __name__ == "__main__":
    print("\n✅ Unified Engineering Context Engine Ready!")
    
    while True:
        user_query = input("\nAsk your Unified Engine: ")
        if user_query.lower() in ['exit', 'quit']:
            break
            
        print("\nRouting and Generating...")
        response = query_engine.query(user_query)
        print(f"\n--- ANSWER ---\n{response.response}\n--------------")